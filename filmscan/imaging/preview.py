"""プレビュー生成モジュール（詳細設計書 5.7節）。"""

from __future__ import annotations

import cv2
import numpy as np

#: 初期値（要調整）。
DEFAULT_MAX_DIMENSION = 1600


def generate_preview(pixels: np.ndarray, max_dimension: int = DEFAULT_MAX_DIMENSION) -> np.ndarray:
    h, w = pixels.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_dimension:
        return pixels

    scale = max_dimension / long_edge
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(pixels, new_size, interpolation=cv2.INTER_AREA)
