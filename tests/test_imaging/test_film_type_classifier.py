import numpy as np

from filmscan.core.models import ColorType, NegaPosiType, Point, QuadCorners
from filmscan.imaging.film_area_detector import DetectionResult
from filmscan.imaging.film_type_classifier import classify_film_type


def _quad(x0, y0, x1, y1):
    return QuadCorners(Point(x0, y0), Point(x1, y0), Point(x1, y1), Point(x0, y1))


def test_color_negative_not_misclassified_as_monochrome_for_achromatic_subject():
    """基本設計書8章の要件：被写体が無彩色でも、オレンジ色のフィルムベースから
    カラーネガであると判定できなければならない。"""
    h, w = 400, 600
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = (0.9, 0.55, 0.3)
    img[50:350, 80:520] = (0.5, 0.5, 0.5)

    detection = DetectionResult(
        film_area=_quad(0, 0, w, h), image_area=_quad(80, 50, 520, 350), confidence=1.0
    )
    result = classify_film_type(img, detection)

    assert result.color_type == ColorType.COLOR
    assert result.negapos_type == NegaPosiType.NEGATIVE


def test_monochrome_positive():
    h, w = 400, 600
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = (0.15, 0.15, 0.15)
    img[50:350, 80:520] = (0.6, 0.6, 0.6)

    detection = DetectionResult(
        film_area=_quad(0, 0, w, h), image_area=_quad(80, 50, 520, 350), confidence=1.0
    )
    result = classify_film_type(img, detection)

    assert result.color_type == ColorType.MONOCHROME
    assert result.negapos_type == NegaPosiType.POSITIVE
