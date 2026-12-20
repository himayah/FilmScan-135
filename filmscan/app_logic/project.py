"""プロジェクト・セッション管理（詳細設計書 6.2節）。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from filmscan.app_logic.app_settings_repository import AppSettingsRepository
from filmscan.app_logic.settings_repository import SettingsRepository
from filmscan.app_logic.undo_redo import UndoRedoManager
from filmscan.core.exceptions import FilmScanError, InvalidCornersError
from filmscan.core.models import (
    AppSettings,
    ColorCorrectionParams,
    ColorType,
    CropTarget,
    CURRENT_SCHEMA_VERSION,
    InvertMode,
    MirrorMode,
    NegaPosiType,
    OutputFormat,
    Point,
    PreviewStage,
    ProcessingSettings,
    QuadCorners,
    SourceImageRef,
)
from filmscan.imaging.common import LoadedImage
from filmscan.imaging.film_area_detector import detect_film_area
from filmscan.imaging.film_type_classifier import classify_film_type
from filmscan.imaging.frame_type_classifier import classify_frame_type
from filmscan.imaging.geometry import apply_geometric_correction, determine_output_size
from filmscan.imaging.loader import SUPPORTED_EXTENSIONS, check_image_readable, load_image
from filmscan.imaging.negapos import apply_negapos_conversion
from filmscan.imaging.preview import DEFAULT_MAX_DIMENSION, generate_preview
from filmscan.imaging.saver import save_output_image
from filmscan.platform.base import PlatformService

logger = logging.getLogger(__name__)

_OUTPUT_FORMAT_EXTENSION = {
    OutputFormat.JPEG: ".jpg",
    OutputFormat.PNG: ".png",
    OutputFormat.TIFF: ".tiff",
}

# フィルム領域検出が完全に失敗した場合（detect_film_area()がfilm_area=Noneを返す場合）の
# 暫定四隅として使う、画像中央に対する比率。基本設計書「自動判別に失敗しても手動操作のみで
# 処理を完了できる」という原則に対応する。
_CENTRAL_FALLBACK_RATIO = 0.8


def _central_fallback_quad(height: int, width: int) -> QuadCorners:
    margin_x = width * (1 - _CENTRAL_FALLBACK_RATIO) / 2
    margin_y = height * (1 - _CENTRAL_FALLBACK_RATIO) / 2
    return QuadCorners(
        top_left=Point(margin_x, margin_y),
        top_right=Point(width - margin_x, margin_y),
        bottom_right=Point(width - margin_x, height - margin_y),
        bottom_left=Point(margin_x, height - margin_y),
    )


class ProjectController:
    def __init__(self, platform_service: PlatformService):
        self._platform_service = platform_service
        self._settings_repository = SettingsRepository()
        self._app_settings: AppSettings = AppSettingsRepository(platform_service).load()
        self._image_paths: list[Path] = []
        self._failed_paths: dict[Path, Exception] = {}

    def load_images(self, paths: list[Path]) -> None:
        """ファイル一覧に画像を追加する。読み込みに失敗したファイルはスキップし、
        第9章のエラー処理に従って記録する。ここではcheck_image_readable()による
        軽量な検証に留め、画素データのフルデコードはopen_session()時の一度きりにする
        （load_image()を呼ぶと、ユーザーが選択した際に再度デコードすることになり、
        同じ画像を二重にデコードしてしまうため）。"""
        for path in paths:
            try:
                check_image_readable(path)
            except FilmScanError as exc:
                self._failed_paths[path] = exc
                logger.error("画像の読み込みに失敗しました: %s (%s)", path, exc)
                continue
            self._image_paths.append(path)

    def image_paths(self) -> list[Path]:
        return list(self._image_paths)

    def find_images_in_folder(self, folder: Path) -> list[Path]:
        """指定フォルダ直下（サブフォルダは対象外）にある対応拡張子の画像ファイルを
        列挙する。GUI層の「フォルダを開く」操作から呼び出される（基本設計書9.1節）。"""
        return sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    def open_session(self, image_path: Path) -> "ImageSession":
        """指定画像のImageSessionを生成する。SettingsRepository.load()で既存の処理設定が
        あれば復元し、なければ自動検出を実行して初期設定を組み立てる。"""
        loaded_image = load_image(image_path)
        session = ImageSession(loaded_image, self._settings_repository, self._app_settings)

        existing = self._settings_repository.load(image_path)
        if existing is not None:
            session.settings = existing
        else:
            session.run_auto_detection()

        return session


class ImageSession:
    def __init__(
        self,
        loaded_image: LoadedImage,
        settings_repository: SettingsRepository,
        app_settings: AppSettings,
    ):
        self.loaded_image = loaded_image
        self.settings: Optional[ProcessingSettings] = None
        self.undo_manager = UndoRedoManager()
        self._settings_repository = settings_repository
        self._app_settings = app_settings

    def run_auto_detection(self) -> None:
        """5.2〜5.4節の検出・判別関数を呼び出し、その結果からProcessingSettingsの初期値を
        組み立てる。ネガ/ポジがPOSITIVEと判定された場合はinvert_modeをInvertMode.NONEに、
        NEGATIVEと判定された場合はInvertMode.FILM_BASEに設定する（基本設計書10.1節）。
        カラー/モノクロ・判型・ネガ/ポジのいずれかがUNKNOWNの場合も、デフォルト値
        （9.3節参照）を設定した上で処理を継続できる状態にする。"""
        pixels = self.loaded_image.pixels

        detection = detect_film_area(pixels)
        frame_result = classify_frame_type(detection)
        film_type_result = classify_film_type(pixels, detection)

        film_area_corners = detection.film_area
        image_area_corners = detection.image_area
        if film_area_corners is None and image_area_corners is None:
            # ストリップ左右端自体が検出できなかった場合（5.2節）。画像中央80%を暫定の
            # 四隅として設定し、四隅ハンドルをドラッグする手動操作で処理を完了できるように
            # する（基本設計書「自動判別に失敗しても手動操作のみで処理を完了できる」）。
            fallback = _central_fallback_quad(*pixels.shape[:2])
            film_area_corners = fallback
            image_area_corners = fallback

        color_type = film_type_result.color_type
        if color_type == ColorType.UNKNOWN:
            color_type = ColorType.COLOR  # 9.3節：不明時はカラーを仮定する

        negapos_type = film_type_result.negapos_type
        if negapos_type == NegaPosiType.UNKNOWN:
            negapos_type = NegaPosiType.NEGATIVE  # 9.3節：不明時はネガを仮定する

        invert_mode = InvertMode.NONE if negapos_type == NegaPosiType.POSITIVE else InvertMode.FILM_BASE

        crop_target = (
            CropTarget.IMAGE_AREA if detection.image_area is not None else CropTarget.FILM_AREA
        )

        output_format = self._app_settings.default_output_format
        output_quality = (
            self._app_settings.default_jpeg_quality if output_format == OutputFormat.JPEG else None
        )

        new_settings = ProcessingSettings(
            schema_version=CURRENT_SCHEMA_VERSION,
            source_image=SourceImageRef(
                path=str(self.loaded_image.source_path),
                size_bytes=self.loaded_image.file_size_bytes,
                mtime=self.loaded_image.file_mtime,
            ),
            frame_type=frame_result.frame_type,
            film_area_corners=film_area_corners,
            image_area_corners=image_area_corners,
            crop_target=crop_target,
            color_type=color_type,
            negapos_type=negapos_type,
            rotation_angle=0.0,
            mirror_mode=MirrorMode.NONE,
            invert_mode=invert_mode,
            color_correction=ColorCorrectionParams(
                film_base_rgb=film_type_result.estimated_film_base_rgb
            ),
            output_size_long_edge=self._app_settings.default_output_long_edge,
            output_format=output_format,
            output_quality=output_quality,
        )

        if self.settings is None:
            # 自動検出の初回実行時はpush()を呼ばない（6.3節）。
            self.settings = new_settings
        else:
            # 「再検出」操作：上書き前の設定をbefore、再検出結果をafterとしてpushする。
            self.undo_manager.push(self.settings, new_settings)
            self.settings = new_settings

    def apply_manual_edit(
        self, mutate_fn: Callable[[ProcessingSettings], ProcessingSettings]
    ) -> None:
        """現在のsettingsをmutate_fnで変更し、変更前後をundo_managerに積んでから
        settingsを更新する。"""
        before = self.settings
        after = mutate_fn(before)
        self.undo_manager.push(before, after)
        self.settings = after

    def can_undo(self) -> bool:
        return self.undo_manager.can_undo()

    def can_redo(self) -> bool:
        return self.undo_manager.can_redo()

    def undo(self) -> None:
        """undo_managerから1つ前のProcessingSettingsを取り出して復元する。
        apply_manual_edit()とは異なり、新たなundo履歴をpushしない。"""
        self.settings = self.undo_manager.undo()

    def redo(self) -> None:
        self.settings = self.undo_manager.redo()

    def _crop_corners(self) -> Optional[QuadCorners]:
        if self.settings.crop_target == CropTarget.FILM_AREA:
            return self.settings.film_area_corners
        return self.settings.image_area_corners

    def render_preview(self, stage: PreviewStage) -> np.ndarray:
        """PreviewStageは元画像/検出枠付き/幾何学的補正後/反転処理後のいずれか。
        5.5〜5.7節の関数を必要な範囲で呼び出し、5.7節のgenerate_previewで縮小してから返す。"""
        pixels = self.loaded_image.pixels

        if stage in (PreviewStage.ORIGINAL, PreviewStage.WITH_DETECTION_OVERLAY):
            # 検出枠自体の描画はGUI層（ImageCanvas）が別レイヤーのベクター図形として行う
            # （7.3節）ため、ここでは画素データ自体は元画像と同一でよい。
            return generate_preview(pixels)

        corners = self._crop_corners()
        if corners is None:
            return generate_preview(pixels)

        # プレビューはどのみちgenerate_preview()でDEFAULT_MAX_DIMENSIONへ縮小されるため、
        # 幾何学的補正自体を最終出力サイズ(output_size_long_edge、数千pxに達しうる)で
        # 行うのは無駄である。save()（フル解像度が必須）とは異なり、ここでは
        # プレビュー表示に必要な解像度に留める。
        preview_long_edge = min(self.settings.output_size_long_edge, DEFAULT_MAX_DIMENSION)
        corrected = apply_geometric_correction(
            pixels,
            corners,
            self.settings.frame_type,
            self.settings.rotation_angle,
            self.settings.mirror_mode,
            preview_long_edge,
        )
        if stage == PreviewStage.GEOMETRIC_CORRECTED:
            return generate_preview(corrected)

        converted = apply_negapos_conversion(
            corrected,
            self.settings.color_type,
            self.settings.invert_mode,
            self.settings.color_correction,
        )
        return generate_preview(converted)

    def output_exceeds_source_resolution(self) -> bool:
        """5.5.1節：出力長辺画素数が元画像の実測解像度を超えるかどうかを判定する。
        GUI層（7.4節）はこのメソッド経由でのみ判定し、imaging層を直接呼び出さない
        （3.2節の依存方向を遵守するため）。"""
        corners = self._crop_corners()
        if corners is None:
            return False
        size_result = determine_output_size(
            corners, self.settings.frame_type, self.settings.output_size_long_edge
        )
        return size_result.exceeds_source_resolution

    def save(self) -> Path:
        """フル解像度の元画像に対して5.5〜5.6節をフル解像度で再実行し、5.8節の
        save_output_image()で保存する。保存後、処理設定も書き出す。本メソッドはGUIスレッド
        から直接呼ばず、必ず6.5節の方式でバックグラウンドスレッドから呼び出す。"""
        corners = self._crop_corners()
        if corners is None:
            raise InvalidCornersError("切り出し範囲の四隅が指定されていません")

        corrected = apply_geometric_correction(
            self.loaded_image.pixels,
            corners,
            self.settings.frame_type,
            self.settings.rotation_angle,
            self.settings.mirror_mode,
            self.settings.output_size_long_edge,
        )
        converted = apply_negapos_conversion(
            corrected,
            self.settings.color_type,
            self.settings.invert_mode,
            self.settings.color_correction,
        )

        source_path = Path(self.settings.source_image.path)
        ext = _OUTPUT_FORMAT_EXTENSION[self.settings.output_format]
        output_path = source_path.parent / "processed" / f"{source_path.stem}_processed{ext}"

        saved_path = save_output_image(
            converted,
            output_path,
            self.settings.output_format,
            self.settings.output_quality,
            self.loaded_image.bit_depth,
            self.loaded_image.icc_profile,
        )

        self._settings_repository.save(self.settings)
        return saved_path
