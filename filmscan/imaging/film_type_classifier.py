"""フィルム種別判別モジュール（詳細設計書 5.4節）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from filmscan.core.models import ColorType, NegaPosiType
from filmscan.imaging.film_area_detector import DetectionResult

#: 初期値（要調整）。
_ORANGE_HUE_RANGE_DEG = (10.0, 50.0)
_ORANGE_SATURATION_MIN = 0.15
_IMAGE_AREA_SATURATION_PERCENTILE = 90
_IMAGE_AREA_SATURATION_THRESHOLD = 0.12


@dataclass(frozen=True)
class FilmTypeResult:
    color_type: ColorType
    color_confidence: float
    negapos_type: NegaPosiType
    negapos_confidence: float
    estimated_film_base_rgb: Optional[tuple[float, float, float]]


def classify_film_type(pixels: np.ndarray, detection: DetectionResult) -> FilmTypeResult:
    film_base_rgb = _estimate_film_base_rgb(pixels, detection)
    base_is_orange = _is_orange_base(film_base_rgb)
    color_type, color_confidence = _classify_color(pixels, detection, film_base_rgb, base_is_orange)
    negapos_type, negapos_confidence = _classify_negapos(
        pixels, detection, film_base_rgb, color_type, base_is_orange
    )

    return FilmTypeResult(
        color_type=color_type,
        color_confidence=color_confidence,
        negapos_type=negapos_type,
        negapos_confidence=negapos_confidence,
        estimated_film_base_rgb=film_base_rgb,
    )


def _estimate_film_base_rgb(
    pixels: np.ndarray, detection: DetectionResult
) -> Optional[tuple[float, float, float]]:
    """5.4.1節：フィルム領域内かつ画像領域外の差分領域からフィルムベース色を推定する。"""
    if detection.film_area is None or detection.image_area is None:
        return None

    h, w = pixels.shape[:2]
    film_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(film_mask, _quad_to_int_points(detection.film_area), 255)

    image_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(image_mask, _quad_to_int_points(detection.image_area), 255)

    diff_mask = cv2.bitwise_and(film_mask, cv2.bitwise_not(image_mask))
    if cv2.countNonZero(diff_mask) == 0:
        return None

    mean = cv2.mean(pixels, mask=diff_mask)
    return (float(mean[0]), float(mean[1]), float(mean[2]))


def _is_orange_base(film_base_rgb: Optional[tuple[float, float, float]]) -> bool:
    if film_base_rgb is None:
        return False
    hue_deg, saturation = _rgb_to_hue_saturation(film_base_rgb)
    return (
        _ORANGE_HUE_RANGE_DEG[0] <= hue_deg <= _ORANGE_HUE_RANGE_DEG[1]
        and saturation >= _ORANGE_SATURATION_MIN
    )


def _classify_color(
    pixels: np.ndarray,
    detection: DetectionResult,
    film_base_rgb: Optional[tuple[float, float, float]],
    base_is_orange: bool,
) -> tuple[ColorType, float]:
    subject_has_color = False
    if detection.image_area is not None:
        h, w = pixels.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, _quad_to_int_points(detection.image_area), 255)
        hsv = cv2.cvtColor(pixels.astype(np.float32), cv2.COLOR_RGB2HSV)
        saturation_channel = hsv[:, :, 1][mask > 0]
        if saturation_channel.size > 0:
            percentile_value = float(
                np.percentile(saturation_channel, _IMAGE_AREA_SATURATION_PERCENTILE)
            )
            subject_has_color = percentile_value >= _IMAGE_AREA_SATURATION_THRESHOLD

    if base_is_orange or subject_has_color:
        confidence = 0.85 if (base_is_orange and subject_has_color) else 0.6
        return ColorType.COLOR, confidence

    if film_base_rgb is None and detection.image_area is None:
        return ColorType.UNKNOWN, 0.0

    return ColorType.MONOCHROME, 0.55


def _classify_negapos(
    pixels: np.ndarray,
    detection: DetectionResult,
    film_base_rgb: Optional[tuple[float, float, float]],
    color_type: ColorType,
    base_is_orange: bool,
) -> tuple[NegaPosiType, float]:
    if film_base_rgb is not None:
        if color_type == ColorType.COLOR:
            # カラーネガ特有のオレンジマスクの有無は、ネガ/ポジ判別において単純な
            # 輝度しきい値より強い手掛かりである（オレンジマスクはカラーネガの
            # 化学的副産物であり、カラーポジのクリアなベースには存在しないため）。
            # 両者とも素抜け部分の輝度自体は高くなりがちで、輝度だけでは判別できない。
            if base_is_orange:
                return NegaPosiType.NEGATIVE, 0.9
            return NegaPosiType.POSITIVE, 0.7

        # モノクロには色相の手掛かりがないため、フィルムベース輝度で判定する
        # （要実機較正のヒューリスティック。論点D1/D2と同種）。
        base_luma = sum(film_base_rgb) / 3.0
        if base_luma >= 0.5:
            return NegaPosiType.NEGATIVE, min(1.0, (base_luma - 0.5) * 2.0 + 0.5)
        return NegaPosiType.POSITIVE, min(1.0, (0.5 - base_luma) * 2.0 + 0.5)

    if detection.image_area is not None:
        h, w = pixels.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, _quad_to_int_points(detection.image_area), 255)
        gray = cv2.cvtColor(pixels.astype(np.float32), cv2.COLOR_RGB2GRAY)
        values = gray[mask > 0]
        if values.size > 0:
            # 補助的な手掛かり：自然な被写体は中間輝度を中心とした山型分布になりやすい。
            # 明確な根拠ではないため信頼度は低めとする。
            mean_luma = float(values.mean())
            if mean_luma >= 0.5:
                return NegaPosiType.POSITIVE, 0.3
            return NegaPosiType.NEGATIVE, 0.3

    return NegaPosiType.UNKNOWN, 0.0


def _rgb_to_hue_saturation(rgb: tuple[float, float, float]) -> tuple[float, float]:
    pixel = np.array([[[rgb[0], rgb[1], rgb[2]]]], dtype=np.float32)
    hsv = cv2.cvtColor(pixel, cv2.COLOR_RGB2HSV)[0, 0]
    return float(hsv[0]), float(hsv[1])


def _quad_to_int_points(quad) -> np.ndarray:
    return np.array(quad.as_list(), dtype=np.int32)
