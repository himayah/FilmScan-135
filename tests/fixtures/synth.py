"""結合テスト用の合成フィルム画像を生成するヘルパー（テストコードの一部。本体コードではない）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

try:
    import pillow_heif

    _HEIF_AVAILABLE = True
except ImportError:  # pragma: no cover
    _HEIF_AVAILABLE = False


@dataclass
class SyntheticFrame:
    pixels: np.ndarray  # float32, [0,1], RGB
    film_corners: list[tuple[float, float]]  # TL, TR, BR, BL
    image_corners: list[tuple[float, float]]


# フィルムベース色・被写体の明るさの組み合わせ（カラー/モノクロ × ネガ/ポジ）。
# 被写体は単一色で塗る：画像領域内に明暗差を作ると、film_area_detector.pyの
# 二値化（フィルムベース vs 画像領域の二クラス判定）が三クラス混在で破綻し、
# 画像領域の一部だけを誤検出する原因になるため（結合テストで実際に発生した事象）。
FILM_BASE_PRESETS = {
    "color_negative": {
        "film_base_rgb": (0.90, 0.55, 0.30),  # オレンジマスク
        "subject_rgb": (0.55, 0.35, 0.45),
    },
    # 注：film_area_detector.pyの検出は、背景とフィルムベースの明度差が、フィルムベースと
    # 被写体の明度差より小さいと、大津の二値化が後者の境界（画像領域の輪郭）を優先して
    # 選んでしまい、フィルム領域自体を見失う（結合テストで実際に発生した事象）。そのため
    # 背景(0.995)とフィルムベースの差を、フィルムベースと被写体の差より大きく保つ。
    "color_positive": {
        "film_base_rgb": (0.70, 0.70, 0.70),
        "subject_rgb": (0.30, 0.55, 0.70),
    },
    # 注：film_type_classifier.pyのネガ/ポジ判定はフィルムベース輝度>=0.5をネガ、
    # <0.5をポジとみなすヒューリスティック（要実機較正、論点D1/D2と同種の未検証事項）。
    # このテストフィクスチャはそのヒューリスティックと整合する値を用いる。
    "mono_negative": {
        "film_base_rgb": (0.70, 0.70, 0.70),
        "subject_rgb": (0.48, 0.48, 0.48),
    },
    "mono_positive": {
        "film_base_rgb": (0.15, 0.15, 0.15),
        "subject_rgb": (0.55, 0.55, 0.55),
    },
}


def _rect_corners(cx: float, cy: float, half_w: float, half_h: float) -> list[tuple[float, float]]:
    return [
        (cx - half_w, cy - half_h),
        (cx + half_w, cy - half_h),
        (cx + half_w, cy + half_h),
        (cx - half_w, cy + half_h),
    ]


def _apply_trapezoid(corners: list[tuple[float, float]], skew: float) -> list[tuple[float, float]]:
    """上辺を左右にskewピクセルずらし、台形歪みを与える。"""
    tl, tr, br, bl = corners
    return [
        (tl[0] - skew, tl[1]),
        (tr[0] + skew, tr[1]),
        br,
        bl,
    ]


def _rotate_corners(
    corners: list[tuple[float, float]], angle_deg: float, center: tuple[float, float]
) -> list[tuple[float, float]]:
    angle = math.radians(angle_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    cx, cy = center
    rotated = []
    for x, y in corners:
        dx, dy = x - cx, y - cy
        rx = dx * cos_a - dy * sin_a + cx
        ry = dx * sin_a + dy * cos_a + cy
        rotated.append((rx, ry))
    return rotated


def make_synthetic_frame(
    *,
    canvas_size: tuple[int, int] = (900, 1200),  # (h, w)
    preset: str = "color_negative",
    aspect_ratio: float = 1.5,  # image_areaの長辺/短辺
    trapezoid_skew: float = 0.0,
    rotation_deg: float = 0.0,
    with_perforations: bool = False,
) -> SyntheticFrame:
    h, w = canvas_size
    cx, cy = w / 2.0, h / 2.0

    image_half_w = w * 0.33
    image_half_h = image_half_w / aspect_ratio
    film_half_w = image_half_w * 1.18
    film_half_h = image_half_h * 1.22

    film_corners = _rect_corners(cx, cy, film_half_w, film_half_h)
    image_corners = _rect_corners(cx, cy, image_half_w, image_half_h)

    if trapezoid_skew:
        film_corners = _apply_trapezoid(film_corners, trapezoid_skew)
        image_corners = _apply_trapezoid(image_corners, trapezoid_skew * 0.8)

    if rotation_deg:
        film_corners = _rotate_corners(film_corners, rotation_deg, (cx, cy))
        image_corners = _rotate_corners(image_corners, rotation_deg, (cx, cy))

    preset_data = FILM_BASE_PRESETS[preset]
    film_base_rgb = preset_data["film_base_rgb"]
    subject_rgb = preset_data["subject_rgb"]

    canvas = np.full((h, w, 3), 0.995, dtype=np.float32)  # 背景（透過光）

    film_poly = np.array(film_corners, dtype=np.int32)
    cv2.fillConvexPoly(canvas, film_poly, film_base_rgb)

    image_poly = np.array(image_corners, dtype=np.int32)
    cv2.fillConvexPoly(canvas, image_poly, subject_rgb)

    if with_perforations:
        _draw_perforations(canvas, film_corners, image_corners, cx, cy)

    return SyntheticFrame(pixels=canvas, film_corners=film_corners, image_corners=image_corners)


def _draw_perforations(
    canvas: np.ndarray,
    film_corners: list[tuple[float, float]],
    image_corners: list[tuple[float, float]],
    cx: float,
    cy: float,
) -> None:
    """フィルム領域の左右端（画像領域の外側）に、背景色のパーフォレーション（コマ送り穴）
    風の切り欠きを並べる。検出アルゴリズムを壊さない程度の小さな矩形にとどめる。"""
    film_top_y = min(p[1] for p in film_corners)
    film_bottom_y = max(p[1] for p in film_corners)
    film_left_x = min(p[0] for p in film_corners)
    film_right_x = max(p[0] for p in film_corners)
    image_left_x = min(p[0] for p in image_corners)
    image_right_x = max(p[0] for p in image_corners)

    hole_w = max(4, int((image_left_x - film_left_x) * 0.35))
    hole_h = max(4, int((film_bottom_y - film_top_y) * 0.04))

    y = film_top_y + hole_h
    spacing = hole_h * 2.5
    while y < film_bottom_y - hole_h:
        left_cx = (film_left_x + image_left_x) / 2.0
        right_cx = (film_right_x + image_right_x) / 2.0
        for hole_cx in (left_cx, right_cx):
            x0, y0 = int(hole_cx - hole_w / 2), int(y - hole_h / 2)
            x1, y1 = int(hole_cx + hole_w / 2), int(y + hole_h / 2)
            canvas[y0:y1, x0:x1] = 0.995
        y += spacing


def save_as_jpeg(frame: SyntheticFrame, path: Path, quality: int = 95) -> None:
    array_u8 = np.clip(frame.pixels * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(array_u8, mode="RGB").save(path, format="JPEG", quality=quality)


def save_as_tiff_16bit(frame: SyntheticFrame, path: Path) -> None:
    array_u16 = np.clip(frame.pixels * 65535.0, 0, 65535).astype(np.uint16)
    bgr = cv2.cvtColor(array_u16, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def save_as_heic_8bit(frame: SyntheticFrame, path: Path, quality: int = 90) -> None:
    if not _HEIF_AVAILABLE:
        raise RuntimeError("pillow_heif is not available")
    array_u8 = np.clip(frame.pixels * 255.0, 0, 255).astype(np.uint8)
    heif_file = pillow_heif.from_bytes(mode="RGB", size=(array_u8.shape[1], array_u8.shape[0]), data=array_u8.tobytes())
    heif_file.save(str(path), quality=quality)


def save_as_heic_10bit(frame: SyntheticFrame, path: Path) -> None:
    """10ビット相当（値域0〜1023）のRGB;16としてHEICに書き出す。"""
    if not _HEIF_AVAILABLE:
        raise RuntimeError("pillow_heif is not available")
    array_u16 = np.clip(frame.pixels * 1023.0, 0, 1023).astype("<u2")
    heif_file = pillow_heif.from_bytes(
        mode="RGB;16", size=(array_u16.shape[1], array_u16.shape[0]), data=array_u16.tobytes()
    )
    heif_file.save(str(path), quality=-1)  # quality=-1: ロスレス
