"""ネガポジ変換モジュール（詳細設計書 5.6節）。"""

from __future__ import annotations

import numpy as np

from filmscan.core.models import ColorCorrectionParams, ColorType, InvertMode


def apply_negapos_conversion(
    pixels: np.ndarray,
    color_type: ColorType,
    invert_mode: InvertMode,
    params: ColorCorrectionParams,
) -> np.ndarray:
    """pixelsは幾何学的補正後の画像。float32、値域[0,1]に正規化済みであることを前提とする。"""
    if invert_mode == InvertMode.NONE:
        return pixels

    if invert_mode == InvertMode.SIMPLE:
        return np.clip(1.0 - pixels, 0.0, 1.0)

    # InvertMode.FILM_BASE
    if color_type == ColorType.MONOCHROME:
        return _apply_film_base_monochrome(pixels, params)
    return _apply_film_base_color(pixels, params)


def _apply_film_base_color(pixels: np.ndarray, params: ColorCorrectionParams) -> np.ndarray:
    film_base = np.array(params.film_base_rgb or (1.0, 1.0, 1.0), dtype=np.float32)
    film_base = np.where(film_base <= 1e-6, 1e-6, film_base)

    normalized = pixels / film_base

    if params.orange_mask_gain is not None:
        gain = np.array(params.orange_mask_gain, dtype=np.float32)
        normalized = normalized * gain

    inverted = 1.0 - normalized

    black_point = np.array(params.black_point, dtype=np.float32)
    white_point = np.array(params.white_point, dtype=np.float32)
    span = np.where((white_point - black_point) <= 1e-6, 1e-6, white_point - black_point)
    stretched = np.clip((inverted - black_point) / span, 0.0, 1.0)

    gamma = params.gamma if params.gamma > 1e-6 else 1.0
    output = np.power(stretched, 1.0 / gamma)
    return np.clip(output, 0.0, 1.0).astype(np.float32)


def _apply_film_base_monochrome(
    pixels: np.ndarray, params: ColorCorrectionParams
) -> np.ndarray:
    inverted = 1.0 - pixels

    black_point = params.black_point[0] if params.black_point[0] > 1e-9 else 0.0
    white_point = params.white_point[0] if params.white_point[0] > 1e-9 else 1.0
    span = white_point - black_point if (white_point - black_point) > 1e-6 else 1e-6
    stretched = np.clip((inverted - black_point) / span, 0.0, 1.0)

    return stretched.astype(np.float32)
