"""判型判別モジュール（詳細設計書 5.3節）。"""

from __future__ import annotations

import math
from dataclasses import dataclass

from filmscan.core.models import FRAME_ASPECT_RATIOS, FrameType
from filmscan.imaging.film_area_detector import DetectionResult

#: 初期値（要調整）。詳細設計書12章 論点D1で、実機テスト画像による較正が必要と明記している。
_HALF_RATIO_RANGE = (1.2, 1.45)
_NORMAL_RATIO_RANGE = (1.45, 1.8)
_PANORAMA_RATIO_MIN = 1.8


@dataclass(frozen=True)
class FrameTypeResult:
    frame_type: FrameType
    confidence: float


def classify_frame_type(detection: DetectionResult) -> FrameTypeResult:
    if detection.image_area is None:
        return FrameTypeResult(FrameType.UNKNOWN, 0.0)

    long_edge, short_edge = _measure_edges(detection.image_area)
    if short_edge <= 0:
        return FrameTypeResult(FrameType.UNKNOWN, 0.0)

    ratio = long_edge / short_edge

    if _HALF_RATIO_RANGE[0] <= ratio < _HALF_RATIO_RANGE[1]:
        frame_type = FrameType.HALF
        reference = FRAME_ASPECT_RATIOS[FrameType.HALF]
    elif _NORMAL_RATIO_RANGE[0] <= ratio < _NORMAL_RATIO_RANGE[1]:
        frame_type = FrameType.NORMAL
        reference = FRAME_ASPECT_RATIOS[FrameType.NORMAL]
    elif ratio >= _PANORAMA_RATIO_MIN:
        frame_type = FrameType.PANORAMA
        reference = None  # パノラマは複数方式があり固定基準値を設けない（5.5節）
    else:
        return FrameTypeResult(FrameType.UNKNOWN, 0.0)

    if reference is None:
        # パノラマは基準値との乖離で信頼度を下げられないため、範囲内であることのみで
        # 一定の信頼度を与える。
        confidence = 0.7
    else:
        deviation = abs(ratio - reference) / reference
        confidence = max(0.0, 1.0 - deviation * 2.0)

    return FrameTypeResult(frame_type, confidence)


def _measure_edges(quad) -> tuple[float, float]:
    """四隅の対辺の長さをそれぞれ平均し、長辺・短辺を求める。"""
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
