"""メインウィンドウ（詳細設計書 7.1節）。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPointF, QThreadPool
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt

from filmscan.app_logic.app_settings_repository import AppSettingsRepository
from filmscan.app_logic.project import ImageSession, ProjectController
from filmscan.core.models import (
    AppSettings,
    CropTarget,
    PreviewStage,
    ProcessingSettings,
    QuadCorners,
)
from filmscan.gui.dialogs import confirm, show_error
from filmscan.gui.file_list_widget import FileListWidget
from filmscan.gui.image_canvas import ImageCanvas
from filmscan.gui.image_convert import pixels_to_qpixmap
from filmscan.gui.side_panel import SidePanel
from filmscan.gui.workers import FunctionWorker
from filmscan.platform.base import PlatformService

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(
        self,
        project_controller: ProjectController,
        app_settings: AppSettings,
        platform_service: PlatformService,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(self.tr("35mmフィルム画像デジタル化アプリケーション"))
        self.setAcceptDrops(True)

        self._project_controller = project_controller
        self._app_settings = app_settings
        self._platform_service = platform_service
        self._app_settings_repository = AppSettingsRepository(platform_service)
        self._thread_pool = QThreadPool()
        # QRunnable自体はQObjectではないため、スレッド完了前にPython側の参照が消えると
        # signals（QObject）が破棄され、finished/failedのemitに失敗する。完了まで
        # 明示的に参照を保持する。
        self._active_workers: list[FunctionWorker] = []

        self._current_session: Optional[ImageSession] = None
        self._current_image_path: Optional[Path] = None
        self._preview_stage = PreviewStage.WITH_DETECTION_OVERLAY
        # render_preview()は6.5節が明示するとおり重い処理（幾何学的補正・ネガポジ変換を
        # 含みうる）であり、本来GUIスレッドで直接呼んではならない。設定変更のたびに
        # 新しいワーカーを起動すると完了順序が入れ替わる可能性があるため、
        # 要求ごとに連番を振り、最新の要求以外の結果は反映時に破棄する。
        self._preview_request_seq = 0

        self.file_list = FileListWidget()
        self.image_canvas = ImageCanvas()
        self.side_panel = SidePanel()

        self._build_layout()
        self._build_menu_bar()
        self._connect_signals()

    # ------------------------------------------------------------------
    # 画面構築
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.file_list)
        splitter.addWidget(self._build_center_pane())
        splitter.addWidget(self.side_panel)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

    def _build_menu_bar(self) -> None:
        """基本設計書9.1節：ファイル選択ダイアログ・フォルダ指定による読み込みと、6.3節の
        Undo/RedoをGUIから操作できるようにするメニュー（ドラッグ&ドロップのみだった
        従来の読み込み手段、GUI未接続だったUndo/Redoを補う）。"""
        file_menu = self.menuBar().addMenu(self.tr("ファイル"))

        open_files_action = QAction(self.tr("画像を開く..."), self)
        open_files_action.setShortcut(QKeySequence.StandardKey.Open)
        open_files_action.triggered.connect(self._on_open_files_triggered)
        file_menu.addAction(open_files_action)

        open_folder_action = QAction(self.tr("フォルダを開く..."), self)
        open_folder_action.triggered.connect(self._on_open_folder_triggered)
        file_menu.addAction(open_folder_action)

        edit_menu = self.menuBar().addMenu(self.tr("編集"))

        self._undo_action = QAction(self.tr("元に戻す"), self)
        self._undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self._undo_action.setEnabled(False)
        self._undo_action.triggered.connect(self._undo)
        edit_menu.addAction(self._undo_action)

        self._redo_action = QAction(self.tr("やり直す"), self)
        self._redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        self._redo_action.setEnabled(False)
        self._redo_action.triggered.connect(self._redo)
        edit_menu.addAction(self._redo_action)

    def _build_center_pane(self) -> QWidget:
        """表示中のプレビュー段階（どの処理結果を見ているか）を切り替えるボタン列と、
        画面表示のみを回転させるボタンを、1本の横並びツールバーにまとめてキャンバスの
        直上に配置する。【実装時の見直し】機能追加のたびにボタンを縦積みで継ぎ足していた
        ため、画像が表示されるまでに縦方向の無駄な領域ができていた。段階選択ボタンは
        `QButtonGroup`で排他的にチェック可能にし、現在どの段階を表示中かが一目で
        わかるようにする（基本設計書9.1節「直感的な操作フロー」）。"""
        container = QWidget()
        layout = QVBoxLayout(container)

        toolbar = QWidget()
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(0, 0, 0, 0)

        self._stage_buttons: dict[PreviewStage, QPushButton] = {}
        self._stage_button_group = QButtonGroup(self)
        self._stage_button_group.setExclusive(True)
        for stage, label in (
            (PreviewStage.ORIGINAL, self.tr("元画像")),
            (PreviewStage.WITH_DETECTION_OVERLAY, self.tr("検出枠付き")),
            (PreviewStage.GEOMETRIC_CORRECTED, self.tr("幾何学的補正後")),
            (PreviewStage.NEGAPOS_CONVERTED, self.tr("反転処理後")),
        ):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setChecked(stage == self._preview_stage)
            button.clicked.connect(lambda _, s=stage: self._set_preview_stage(s))
            self._stage_button_group.addButton(button)
            toolbar_layout.addWidget(button)
            self._stage_buttons[stage] = button

        toolbar_layout.addStretch(1)

        rotate_view_button = QPushButton(self.tr("表示を90度回転"))
        rotate_view_button.setToolTip(
            self.tr(
                "画面上の表示のみを90度回転します。縦長画像の境界線補正時の"
                "無駄な余白を減らすための機能で、保存される画像には影響しません。"
            )
        )
        rotate_view_button.clicked.connect(self.image_canvas.rotate_view_90)
        toolbar_layout.addWidget(rotate_view_button)

        layout.addWidget(toolbar)
        layout.addWidget(self.image_canvas, stretch=1)
        return container

    # ------------------------------------------------------------------
    # シグナル接続
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self.file_list.imagePathSelected.connect(self._on_image_selected)

        self.side_panel.frameTypeChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(frame_type=v))
        )
        self.side_panel.colorTypeChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(color_type=v))
        )
        self.side_panel.negaposiTypeChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(negapos_type=v))
        )
        self.side_panel.cropTargetChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(crop_target=v))
        )
        self.side_panel.invertModeChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(invert_mode=v))
        )
        self.side_panel.mirrorModeChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(mirror_mode=v))
        )
        self.side_panel.rotationChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(rotation_angle=v))
        )
        self.side_panel.outputLongEdgeChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(output_size_long_edge=v))
        )
        self.side_panel.outputFormatChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(output_format=v))
        )
        self.side_panel.outputQualityChanged.connect(
            lambda v: self._apply_edit(lambda s: s.with_changes(output_quality=v))
        )
        self.side_panel.saveRequested.connect(self._on_save_requested)
        self.side_panel.filmAreaVisibilityToggled.connect(self._on_film_area_visibility_toggled)
        self.side_panel.imageAreaVisibilityToggled.connect(self._on_image_area_visibility_toggled)
        self.side_panel.cropOrientationSwapRequested.connect(self._on_crop_orientation_swap_requested)

        self.image_canvas.cornerMoved.connect(self._on_corner_moved)

    def _start_worker(self, worker: FunctionWorker) -> None:
        self._active_workers.append(worker)
        worker.signals.finished.connect(lambda _result: self._active_workers.remove(worker))
        worker.signals.failed.connect(lambda _exc: self._active_workers.remove(worker))
        self._thread_pool.start(worker)

    def _handle_worker_error(self, exc: Exception) -> None:
        """6.5節5.：バックグラウンドスレッドの未処理例外をGUIスレッドへ伝搬させた際の
        共通処理。9.5節のログ記録と9.2節の画面表示をここに一元化する。"""
        logger.error("バックグラウンド処理でエラーが発生しました: %s", exc, exc_info=exc)
        show_error(self, str(exc))

    # ------------------------------------------------------------------
    # ドラッグ＆ドロップ（8.2節：PlatformServiceを介さずQt標準機能で直接処理する）
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self._load_images_async(paths)

    # ------------------------------------------------------------------
    # ファイル選択ダイアログ・フォルダ指定（基本設計書9.1節、8.1/8.2節のPlatformService経由）
    # ------------------------------------------------------------------

    def _on_open_files_triggered(self) -> None:
        paths = self._platform_service.show_open_file_dialog(self, multiple=True)
        if paths:
            self._load_images_async(paths)

    def _on_open_folder_triggered(self) -> None:
        folder = self._platform_service.show_folder_dialog(self)
        if folder is not None:
            self._open_folder_async(folder)

    def _open_folder_async(self, folder: Path) -> None:
        def task():
            paths = self._project_controller.find_images_in_folder(folder)
            self._project_controller.load_images(paths)
            return self._project_controller.image_paths()

        worker = FunctionWorker(task)
        worker.signals.finished.connect(self._on_images_loaded)
        worker.signals.failed.connect(self._handle_worker_error)
        self._start_worker(worker)

    # ------------------------------------------------------------------
    # 画像読み込み・セッション管理
    # ------------------------------------------------------------------

    def _load_images_async(self, paths: list[Path]) -> None:
        def task():
            self._project_controller.load_images(paths)
            return self._project_controller.image_paths()

        worker = FunctionWorker(task)
        worker.signals.finished.connect(self._on_images_loaded)
        worker.signals.failed.connect(self._handle_worker_error)
        self._start_worker(worker)

    def _on_images_loaded(self, all_paths: list[Path]) -> None:
        existing = {
            Path(self.file_list.item(i).data(Qt.ItemDataRole.UserRole))
            for i in range(self.file_list.count())
        }
        for path in all_paths:
            if path not in existing:
                self.file_list.add_image(path, QIcon(), processed=False)

    def _on_image_selected(self, image_path: Path) -> None:
        self._current_image_path = image_path

        def task():
            return self._project_controller.open_session(image_path)

        worker = FunctionWorker(task)
        worker.signals.finished.connect(self._on_session_opened)
        worker.signals.failed.connect(self._handle_worker_error)
        self._start_worker(worker)

    def _on_session_opened(self, session: ImageSession) -> None:
        self._current_session = session
        self.side_panel.load_settings(session.settings)
        self._refresh_preview()
        self._update_undo_redo_actions()

    # ------------------------------------------------------------------
    # プレビュー表示
    # ------------------------------------------------------------------

    def _set_preview_stage(self, stage: PreviewStage) -> None:
        self._preview_stage = stage
        button = self._stage_buttons.get(stage)
        if button is not None and not button.isChecked():
            button.setChecked(True)
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        """render_preview()は重い処理のため、6.5節の方式でバックグラウンドスレッドから
        呼び出す。完了後のGUI更新（_on_preview_rendered）のみGUIスレッドで行う。"""
        if self._current_session is None:
            return

        self._preview_request_seq += 1
        request_id = self._preview_request_seq
        session = self._current_session
        stage = self._preview_stage

        worker = FunctionWorker(lambda: session.render_preview(stage))
        worker.signals.finished.connect(
            lambda pixels: self._on_preview_rendered(request_id, stage, pixels)
        )
        worker.signals.failed.connect(self._handle_worker_error)
        self._start_worker(worker)

    def _on_preview_rendered(self, request_id: int, stage: PreviewStage, pixels) -> None:
        if request_id != self._preview_request_seq or self._current_session is None:
            # 既により新しいプレビュー要求が発行されている。古い結果は破棄する。
            return

        pixmap = pixels_to_qpixmap(pixels)
        self.image_canvas.set_base_image(pixmap)
        self._apply_overlay_for_current_stage(stage)

    def _apply_overlay_for_current_stage(self, stage: PreviewStage) -> None:
        """検出枠オーバーレイの描画は画素データに依存しないベクター図形（7.3節）のため、
        表示/非表示の切り替えだけであればrender_preview()の再実行（プレビュー再描画の
        バックグラウンドワーカー往復）は不要。_on_preview_rendered()と枠表示切替の
        両方から同じ経路で呼び出す。"""
        if self._current_session is None:
            return
        settings = self._current_session.settings
        original_size = self._current_session.loaded_image.pixels.shape[:2]
        if stage == PreviewStage.WITH_DETECTION_OVERLAY:
            active = (
                settings.film_area_corners
                if settings.crop_target == CropTarget.FILM_AREA
                else settings.image_area_corners
            )
            self.image_canvas.set_overlay(
                settings.film_area_corners, settings.image_area_corners, active, original_size
            )
        else:
            self.image_canvas.set_overlay(None, None, None, original_size)

    def _on_film_area_visibility_toggled(self, visible: bool) -> None:
        self.image_canvas.show_film_area = visible
        self._apply_overlay_for_current_stage(self._preview_stage)

    def _on_image_area_visibility_toggled(self, visible: bool) -> None:
        self.image_canvas.show_image_area = visible
        self._apply_overlay_for_current_stage(self._preview_stage)

    # ------------------------------------------------------------------
    # 設定変更（Undo/Redo経由）
    # ------------------------------------------------------------------

    def _apply_edit(
        self, mutate_fn
    ) -> None:
        if self._current_session is None:
            return
        self._current_session.apply_manual_edit(mutate_fn)
        self._refresh_preview()
        self._update_undo_redo_actions()

    def _undo(self) -> None:
        if self._current_session is None or not self._current_session.can_undo():
            return
        self._current_session.undo()
        self.side_panel.load_settings(self._current_session.settings)
        self._refresh_preview()
        self._update_undo_redo_actions()

    def _redo(self) -> None:
        if self._current_session is None or not self._current_session.can_redo():
            return
        self._current_session.redo()
        self.side_panel.load_settings(self._current_session.settings)
        self._refresh_preview()
        self._update_undo_redo_actions()

    def _update_undo_redo_actions(self) -> None:
        can_undo = self._current_session is not None and self._current_session.can_undo()
        can_redo = self._current_session is not None and self._current_session.can_redo()
        self._undo_action.setEnabled(can_undo)
        self._redo_action.setEnabled(can_redo)

    def _on_corner_moved(self, index: int, scene_pos: QPointF) -> None:
        if self._current_session is None:
            return

        settings = self._current_session.settings
        original_h, original_w = self._current_session.loaded_image.pixels.shape[:2]
        pixmap_size = self.image_canvas.scene().sceneRect()
        if pixmap_size.width() == 0 or pixmap_size.height() == 0:
            return
        scale_x = original_w / pixmap_size.width()
        scale_y = original_h / pixmap_size.height()
        original_pos = (scene_pos.x() * scale_x, scene_pos.y() * scale_y)

        is_film_area = settings.crop_target == CropTarget.FILM_AREA
        current_quad = settings.film_area_corners if is_film_area else settings.image_area_corners
        if current_quad is None:
            return

        points = current_quad.as_list()
        points[index] = original_pos
        new_quad = QuadCorners.from_points(points)

        def mutate(s: ProcessingSettings) -> ProcessingSettings:
            if is_film_area:
                return s.with_changes(film_area_corners=new_quad)
            return s.with_changes(image_area_corners=new_quad)

        self._apply_edit(mutate)

    def _on_crop_orientation_swap_requested(self) -> None:
        """フィルム領域検出（5.2節）が長辺・短辺の向きを取り違えて自動判別した場合に、
        台形補正（5.5節）後の出力がパーフォレーション側に短辺が来る等、判型と矛盾した
        形状になってしまう問題へのユーザー操作による対処。film_area_corners・
        image_area_cornersの両方を同時に`QuadCorners.rotated_90()`で回転させることで、
        どちらの`crop_target`（7.4節）を選んでも向きの整合性が保たれるようにする。"""
        if self._current_session is None:
            return

        def mutate(s: ProcessingSettings) -> ProcessingSettings:
            return s.with_changes(
                film_area_corners=(
                    s.film_area_corners.rotated_90() if s.film_area_corners is not None else None
                ),
                image_area_corners=(
                    s.image_area_corners.rotated_90() if s.image_area_corners is not None else None
                ),
            )

        self._apply_edit(mutate)

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------

    def _on_save_requested(self) -> None:
        session = self._current_session
        if session is None:
            return

        if session.output_exceeds_source_resolution():
            if not confirm(
                self,
                self.tr(
                    "出力サイズが元画像の実測解像度を超えています。"
                    "このまま保存を続行しますか？"
                ),
            ):
                return

        worker = FunctionWorker(session.save)
        worker.signals.finished.connect(self._on_save_finished)
        worker.signals.failed.connect(self._handle_worker_error)
        self._start_worker(worker)

    def _on_save_finished(self, saved_path: Path) -> None:
        if self._current_image_path is not None:
            self.file_list.mark_processed(self._current_image_path)
        QMessageBox.information(
            self, self.tr("保存完了"), self.tr("保存しました: {}").format(saved_path)
        )

    # ------------------------------------------------------------------
    # 終了処理
    # ------------------------------------------------------------------

    def save_app_settings_on_quit(self) -> None:
        self._app_settings_repository.save(self._app_settings)
