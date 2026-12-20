"""共通データ構造定義（詳細設計書 第4章）。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# 4.1 列挙型
# ---------------------------------------------------------------------------


class FrameType(str, Enum):
    NORMAL = "normal"
    HALF = "half"
    PANORAMA = "panorama"
    UNKNOWN = "unknown"


class ColorType(str, Enum):
    COLOR = "color"
    MONOCHROME = "monochrome"
    UNKNOWN = "unknown"


class NegaPosiType(str, Enum):
    NEGATIVE = "negative"
    POSITIVE = "positive"
    UNKNOWN = "unknown"


class CropTarget(str, Enum):
    FILM_AREA = "film_area"
    IMAGE_AREA = "image_area"


class MirrorMode(str, Enum):
    NONE = "none"
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class InvertMode(str, Enum):
    NONE = "none"
    SIMPLE = "simple"
    FILM_BASE = "film_base"


class OutputFormat(str, Enum):
    JPEG = "jpeg"
    PNG = "png"
    TIFF = "tiff"


class PreviewStage(str, Enum):
    """プレビュー表示段階（詳細設計書6.2節 render_preview、7.5節）。"""

    ORIGINAL = "original"
    WITH_DETECTION_OVERLAY = "with_detection_overlay"
    GEOMETRIC_CORRECTED = "geometric_corrected"
    NEGAPOS_CONVERTED = "negapos_converted"


# 判型ごとの基準縦横比（長辺/短辺）。5.3節の判型判別しきい値と5.5節の出力サイズ決定の
# 両方がこの定数を参照し、値を1箇所に集約することで将来の調整時の不整合を防ぐ。
# PANORAMAは複数の方式があり寸法を絶対条件としないため、固定値を設けずこの辞書に含めない。
FRAME_ASPECT_RATIOS: dict[FrameType, float] = {
    FrameType.HALF: 24 / 18,
    FrameType.NORMAL: 36 / 24,
}


# ---------------------------------------------------------------------------
# 4.2 幾何・色補正データクラス
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class QuadCorners:
    """元画像の座標系における四隅座標。順序は左上・右上・右下・左下で固定する。"""

    top_left: Point
    top_right: Point
    bottom_right: Point
    bottom_left: Point

    def as_list(self) -> list[Tuple[float, float]]:
        return [
            self.top_left.to_tuple(),
            self.top_right.to_tuple(),
            self.bottom_right.to_tuple(),
            self.bottom_left.to_tuple(),
        ]

    @staticmethod
    def from_points(points: list[Tuple[float, float]]) -> "QuadCorners":
        if len(points) != 4:
            raise ValueError("QuadCorners requires exactly 4 points")
        tl, tr, br, bl = (Point(x, y) for x, y in points)
        return QuadCorners(tl, tr, br, bl)

    def rotated_90(self) -> "QuadCorners":
        """頂点の実座標は一切変更せず、どの頂点を`top_left`等として扱うかという
        ラベル付けだけを1つ分（90度相当）ずらした新しいQuadCornersを返す。

        `geometry.build_transform_matrix()`（5.5節）は常に`top_left`→`top_right`の辺を
        出力の幅（長辺）、`top_left`→`bottom_left`の辺を出力の高さ（短辺）に対応させる。
        フィルム領域検出（5.2節）が検出したコマの実際の長辺・短辺の向きと、この
        ラベル付けが一致していない場合（撮影スタイルによっては起こりうる）、
        台形補正後の出力が本来の判型の縦横比と逆になり、パーフォレーションが短辺側に
        来るなど不自然な形状になる。このメソッドはラベルを1つ分ずらすことで
        `top_left`→`top_right`辺と`top_left`→`bottom_left`辺を入れ替え、この不一致を
        ユーザー操作（7.4節の「縦横を入れ替え」ボタン）で解消できるようにする。"""
        return QuadCorners(
            top_left=self.bottom_left,
            top_right=self.top_left,
            bottom_right=self.top_right,
            bottom_left=self.bottom_right,
        )


@dataclass(frozen=True)
class ColorCorrectionParams:
    film_base_rgb: Optional[Tuple[float, float, float]] = None
    orange_mask_gain: Optional[Tuple[float, float, float]] = None
    black_point: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    white_point: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    gamma: float = 1.0


# ---------------------------------------------------------------------------
# 4.3 元画像識別・処理設定データクラス
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceImageRef:
    """基本設計書8.2節の識別方法に対応する。"""

    path: str
    size_bytes: int
    mtime: float

    @staticmethod
    def from_path(path: Path) -> "SourceImageRef":
        stat = path.stat()
        return SourceImageRef(
            path=str(path.resolve()),
            size_bytes=stat.st_size,
            mtime=stat.st_mtime,
        )

    def matches(self, path: Path) -> bool:
        try:
            stat = path.stat()
        except OSError:
            return False
        return self.size_bytes == stat.st_size and self.mtime == stat.st_mtime


CURRENT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ProcessingSettings:
    schema_version: int
    source_image: SourceImageRef
    frame_type: FrameType
    film_area_corners: Optional[QuadCorners]
    image_area_corners: Optional[QuadCorners]
    crop_target: CropTarget
    color_type: ColorType
    negapos_type: NegaPosiType
    rotation_angle: float
    mirror_mode: MirrorMode
    invert_mode: InvertMode
    color_correction: ColorCorrectionParams
    output_size_long_edge: int
    output_format: OutputFormat
    output_quality: Optional[int]

    def with_changes(self, **kwargs) -> "ProcessingSettings":
        """Undo/Redo（6.3節）で変更前後のインスタンスをそのまま履歴に積むための補助関数。"""
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# 4.5 アプリケーション全体設定（グローバル設定）
# ---------------------------------------------------------------------------


@dataclass
class AppSettings:
    default_output_long_edge: int = 4000
    default_jpeg_quality: int = 90
    default_output_format: OutputFormat = OutputFormat.JPEG
    last_used_folder: Optional[str] = None
    window_geometry: Optional[dict] = None
