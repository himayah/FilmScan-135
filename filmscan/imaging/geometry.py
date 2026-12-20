"""幾何学的補正モジュール（詳細設計書 5.5節）。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from filmscan.core.models import FRAME_ASPECT_RATIOS, FrameType, MirrorMode, QuadCorners


@dataclass(frozen=True)
class OutputSizeResult:
    width: int
    height: int
    exceeds_source_resolution: bool


def determine_output_size(
    corners: QuadCorners, frame_type: FrameType, long_edge_px: int
) -> OutputSizeResult:
    """7.4節（基本設計書）の優先順位に従って出力矩形サイズを決定する。"""
    measured_long, measured_short = _measure_edges(corners)

    reference_ratio = FRAME_ASPECT_RATIOS.get(frame_type)
    if reference_ratio is not None:
        ratio = reference_ratio
    else:
        # PANORAMA・UNKNOWNは固定の基準縦横比を設けず、常に実測形状に従う（5.5節）。
        ratio = measured_long / measured_short if measured_short > 0 else 1.0

    width = long_edge_px
    height = max(1, round(long_edge_px / ratio))

    exceeds = long_edge_px > measured_long * 1.0

    return OutputSizeResult(width=width, height=height, exceeds_source_resolution=exceeds)


def build_transform_matrix(
    corners: QuadCorners,
    output_size: tuple[int, int],
    rotation_angle: float,
    mirror_mode: MirrorMode,
) -> np.ndarray:
    width, height = output_size
    src = np.array(corners.as_list(), dtype=np.float32)
    dst = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]],
        dtype=np.float32,
    )
    m_perspective = cv2.getPerspectiveTransform(src, dst)

    center = (width / 2.0, height / 2.0)
    rotation_2x3 = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
    m_rotation = np.vstack([rotation_2x3, [0, 0, 1]]).astype(np.float64)

    m_mirror = np.eye(3, dtype=np.float64)
    if mirror_mode == MirrorMode.HORIZONTAL:
        m_mirror[0, 0] = -1.0
        m_mirror[0, 2] = width
    elif mirror_mode == MirrorMode.VERTICAL:
        m_mirror[1, 1] = -1.0
        m_mirror[1, 2] = height

    return m_mirror @ m_rotation @ m_perspective


def apply_geometric_correction(
    pixels: np.ndarray,
    corners: QuadCorners,
    frame_type: FrameType,
    rotation_angle: float,
    mirror_mode: MirrorMode,
    long_edge_px: int,
) -> np.ndarray:
    """pixelsはfloat32・値域[0,1]に正規化済みであることを前提とし、出力も同形式を維持する。"""
    size_result = determine_output_size(corners, frame_type, long_edge_px)
    matrix = build_transform_matrix(
        corners, (size_result.width, size_result.height), rotation_angle, mirror_mode
    )
    output = cv2.warpPerspective(
        pixels,
        matrix,
        (size_result.width, size_result.height),
        flags=cv2.INTER_LANCZOS4,
    )
    return output


def _measure_edges(quad: QuadCorners) -> tuple[float, float]:
    tl, tr, br, bl = quad.top_left, quad.top_right, quad.bottom_right, quad.bottom_left

    top = _distance(tl, tr)
    bottom = _distance(bl, br)
    left = _distance(tl, bl)
    right = _distance(tr, br)

    horizontal = (top + bottom) / 2.0
    vertical = (left + right) / 2.0

    return (max(horizontal, vertical), min(horizontal, vertical))


def _distance(p1, p2) -> float:
    return math.hypot(p2.x - p1.x, p2.y - p1.y)
