"""設定操作ウィジェット（詳細設計書 7.4節）。"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt

from filmscan.core.models import (
    ColorType,
    CropTarget,
    FrameType,
    InvertMode,
    MirrorMode,
    NegaPosiType,
    OutputFormat,
    ProcessingSettings,
)

_FRAME_TYPE_LABELS = {
    FrameType.NORMAL: "通常",
    FrameType.HALF: "ハーフ",
    FrameType.PANORAMA: "パノラマ",
    FrameType.UNKNOWN: "不明",
}
_COLOR_TYPE_LABELS = {ColorType.COLOR: "カラー", ColorType.MONOCHROME: "モノクロ", ColorType.UNKNOWN: "不明"}
_NEGAPOS_LABELS = {NegaPosiType.NEGATIVE: "ネガ", NegaPosiType.POSITIVE: "ポジ", NegaPosiType.UNKNOWN: "不明"}
_INVERT_LABELS = {InvertMode.NONE: "反転なし", InvertMode.SIMPLE: "単純反転", InvertMode.FILM_BASE: "フィルム用反転"}
_MIRROR_LABELS = {MirrorMode.NONE: "なし", MirrorMode.HORIZONTAL: "水平", MirrorMode.VERTICAL: "垂直"}
_OUTPUT_FORMAT_LABELS = {OutputFormat.JPEG: "JPEG", OutputFormat.PNG: "PNG", OutputFormat.TIFF: "TIFF"}


def _fill_combo(combo: QComboBox, labels: dict) -> None:
    for value, label in labels.items():
        combo.addItem(label, value)


def _set_combo_value(combo: QComboBox, value) -> None:
    index = combo.findData(value)
    if index >= 0:
        combo.blockSignals(True)
        combo.setCurrentIndex(index)
        combo.blockSignals(False)


def _combo_enum_value(combo: QComboBox, enum_cls):
    """combo.currentData()から列挙型の値を取り出す。

    【実装時に判明した不具合】FrameType等は`class X(str, Enum)`として定義されている
    （4.1節）ため、`QComboBox.addItem(label, value)`でitem dataとして格納した列挙型は、
    PySide6のQVariant変換により`currentData()`取得時に素の`str`へ変換されてしまい、
    列挙型としての属性（`.value`等）を失う。これに気づかず素の文字列をシグナルで流すと、
    `ProcessingSettings`の該当フィールドが文字列のまま保持され、保存時の
    `settings_repository._settings_to_dict()`（6.1節）で`.value`アクセスが
    `AttributeError: 'str' object has no attribute 'value'`を起こす
    （画像ファイル自体の保存は先に完了済みのため、ユーザーからは「保存はできるが
    毎回エラーが出る」という形で観測される）。`enum_cls(...)`で明示的に列挙型へ
    復元することで、以降は常に正しい型がシグナル経由で流れるようにする。"""
    return enum_cls(combo.currentData())


class SidePanel(QWidget):
    frameTypeChanged = Signal(FrameType)
    colorTypeChanged = Signal(ColorType)
    negaposiTypeChanged = Signal(NegaPosiType)
    cropTargetChanged = Signal(CropTarget)
    invertModeChanged = Signal(InvertMode)
    mirrorModeChanged = Signal(MirrorMode)
    rotationChanged = Signal(float)
    outputLongEdgeChanged = Signal(int)
    outputFormatChanged = Signal(OutputFormat)
    outputQualityChanged = Signal(int)
    saveRequested = Signal()
    filmAreaVisibilityToggled = Signal(bool)
    imageAreaVisibilityToggled = Signal(bool)
    cropOrientationSwapRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        self.frame_type_combo = QComboBox()
        _fill_combo(self.frame_type_combo, _FRAME_TYPE_LABELS)

        self.color_type_combo = QComboBox()
        _fill_combo(self.color_type_combo, _COLOR_TYPE_LABELS)

        self.negapos_combo = QComboBox()
        _fill_combo(self.negapos_combo, _NEGAPOS_LABELS)

        self.crop_film_radio = QRadioButton(self.tr("フィルム領域"))
        self.crop_image_radio = QRadioButton(self.tr("画像領域"))
        self._crop_group = QButtonGroup(self)
        self._crop_group.addButton(self.crop_film_radio)
        self._crop_group.addButton(self.crop_image_radio)

        self.crop_orientation_swap_button = QPushButton(self.tr("縦横を入れ替え"))
        self.crop_orientation_swap_button.setToolTip(
            self.tr(
                "切り出し範囲（フィルム領域・画像領域）の長辺と短辺の対応を入れ替えます。"
                "判型は正しいのに台形補正後にパーフォレーションが短辺側に来てしまう等、"
                "向きが誤って自動判別された場合に使用してください。"
            )
        )

        self.film_area_visibility_checkbox = QCheckBox(self.tr("フィルム領域の枠を表示"))
        self.film_area_visibility_checkbox.setChecked(True)
        self.image_area_visibility_checkbox = QCheckBox(self.tr("画像領域の枠を表示"))
        self.image_area_visibility_checkbox.setChecked(True)

        self.invert_mode_combo = QComboBox()
        _fill_combo(self.invert_mode_combo, _INVERT_LABELS)

        self.mirror_mode_combo = QComboBox()
        _fill_combo(self.mirror_mode_combo, _MIRROR_LABELS)

        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setDecimals(1)

        self.output_long_edge_spin = QSpinBox()
        self.output_long_edge_spin.setRange(100, 20000)

        self.output_format_combo = QComboBox()
        _fill_combo(self.output_format_combo, _OUTPUT_FORMAT_LABELS)

        self.output_quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.output_quality_slider.setRange(1, 100)

        self.save_button = QPushButton(self.tr("保存"))
        self.save_button.setMinimumHeight(36)

        self._build_layout()
        self._connect_signals()

    def _build_layout(self) -> None:
        """操作の自然な流れ（①自動判定結果の確認→②切り出し範囲の調整→③向き補正→
        ④出力設定→⑤保存）に沿って、設定項目を`QGroupBox`単位で上から順に並べる
        （基本設計書9.1節「直感的な操作フロー」、7.1節）。【実装時の見直し】当初は
        全項目を1つの`QFormLayout`へ機能追加のたびに継ぎ足していたため、関連する
        項目がどれなのか一見して分かりにくく、操作順序とも対応していなかった。"""
        info_group = QGroupBox(self.tr("①フィルム情報（自動判定結果の確認）"))
        info_form = QFormLayout()
        info_form.addRow(self.tr("判型"), self.frame_type_combo)
        info_form.addRow(self.tr("カラー/モノクロ"), self.color_type_combo)
        info_form.addRow(self.tr("ネガ/ポジ"), self.negapos_combo)
        info_form.addRow(self.tr("反転方法"), self.invert_mode_combo)
        info_group.setLayout(info_form)

        crop_group = QGroupBox(self.tr("②切り出し範囲"))
        crop_layout = QVBoxLayout()
        crop_target_row = QHBoxLayout()
        crop_target_row.addWidget(self.crop_film_radio)
        crop_target_row.addWidget(self.crop_image_radio)
        crop_layout.addLayout(crop_target_row)
        crop_layout.addWidget(self.crop_orientation_swap_button)
        visibility_row = QHBoxLayout()
        visibility_row.addWidget(self.film_area_visibility_checkbox)
        visibility_row.addWidget(self.image_area_visibility_checkbox)
        crop_layout.addLayout(visibility_row)
        crop_group.setLayout(crop_layout)

        orientation_group = QGroupBox(self.tr("③向き補正"))
        orientation_form = QFormLayout()
        orientation_form.addRow(self.tr("ミラー反転"), self.mirror_mode_combo)
        orientation_form.addRow(self.tr("回転角度"), self.rotation_spin)
        orientation_group.setLayout(orientation_form)

        output_group = QGroupBox(self.tr("④出力設定"))
        output_form = QFormLayout()
        output_form.addRow(self.tr("出力長辺画素数"), self.output_long_edge_spin)
        output_form.addRow(self.tr("出力形式"), self.output_format_combo)
        output_form.addRow(self.tr("JPEG品質"), self.output_quality_slider)
        output_group.setLayout(output_form)

        layout = QVBoxLayout(self)
        layout.addWidget(info_group)
        layout.addWidget(crop_group)
        layout.addWidget(orientation_group)
        layout.addWidget(output_group)
        layout.addStretch(1)
        # ⑤保存：常にパネル最下部に固定し、ウィンドウの高さによらず迷わずアクセスできる
        # ようにする。
        layout.addWidget(self.save_button)

    def _connect_signals(self) -> None:
        self.frame_type_combo.currentIndexChanged.connect(
            lambda _: self.frameTypeChanged.emit(
                _combo_enum_value(self.frame_type_combo, FrameType)
            )
        )
        self.color_type_combo.currentIndexChanged.connect(
            lambda _: self.colorTypeChanged.emit(
                _combo_enum_value(self.color_type_combo, ColorType)
            )
        )
        self.negapos_combo.currentIndexChanged.connect(
            lambda _: self.negaposiTypeChanged.emit(
                _combo_enum_value(self.negapos_combo, NegaPosiType)
            )
        )
        self.crop_film_radio.toggled.connect(
            lambda checked: checked and self.cropTargetChanged.emit(CropTarget.FILM_AREA)
        )
        self.crop_image_radio.toggled.connect(
            lambda checked: checked and self.cropTargetChanged.emit(CropTarget.IMAGE_AREA)
        )
        self.invert_mode_combo.currentIndexChanged.connect(
            lambda _: self.invertModeChanged.emit(
                _combo_enum_value(self.invert_mode_combo, InvertMode)
            )
        )
        self.mirror_mode_combo.currentIndexChanged.connect(
            lambda _: self.mirrorModeChanged.emit(
                _combo_enum_value(self.mirror_mode_combo, MirrorMode)
            )
        )
        self.rotation_spin.valueChanged.connect(self.rotationChanged.emit)
        self.output_long_edge_spin.valueChanged.connect(self.outputLongEdgeChanged.emit)
        self.output_format_combo.currentIndexChanged.connect(
            lambda _: self.outputFormatChanged.emit(
                _combo_enum_value(self.output_format_combo, OutputFormat)
            )
        )
        self.output_quality_slider.valueChanged.connect(self.outputQualityChanged.emit)
        self.save_button.clicked.connect(self.saveRequested.emit)
        self.film_area_visibility_checkbox.toggled.connect(self.filmAreaVisibilityToggled.emit)
        self.image_area_visibility_checkbox.toggled.connect(self.imageAreaVisibilityToggled.emit)
        self.crop_orientation_swap_button.clicked.connect(self.cropOrientationSwapRequested.emit)

    def load_settings(self, settings: ProcessingSettings) -> None:
        """既存セッションを開いた際、シグナルを発火させずに表示を同期する。"""
        _set_combo_value(self.frame_type_combo, settings.frame_type)
        _set_combo_value(self.color_type_combo, settings.color_type)
        _set_combo_value(self.negapos_combo, settings.negapos_type)
        _set_combo_value(self.invert_mode_combo, settings.invert_mode)
        _set_combo_value(self.mirror_mode_combo, settings.mirror_mode)
        _set_combo_value(self.output_format_combo, settings.output_format)

        self.crop_film_radio.blockSignals(True)
        self.crop_image_radio.blockSignals(True)
        if settings.crop_target == CropTarget.FILM_AREA:
            self.crop_film_radio.setChecked(True)
        else:
            self.crop_image_radio.setChecked(True)
        self.crop_film_radio.blockSignals(False)
        self.crop_image_radio.blockSignals(False)

        self.rotation_spin.blockSignals(True)
        self.rotation_spin.setValue(settings.rotation_angle)
        self.rotation_spin.blockSignals(False)

        self.output_long_edge_spin.blockSignals(True)
        self.output_long_edge_spin.setValue(settings.output_size_long_edge)
        self.output_long_edge_spin.blockSignals(False)

        self.output_quality_slider.blockSignals(True)
        self.output_quality_slider.setValue(settings.output_quality or 90)
        self.output_quality_slider.blockSignals(False)
