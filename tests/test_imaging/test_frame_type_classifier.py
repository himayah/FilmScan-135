from filmscan.core.models import FrameType, Point, QuadCorners
from filmscan.imaging.film_area_detector import DetectionResult
from filmscan.imaging.frame_type_classifier import classify_frame_type


def _quad(w, h):
    return QuadCorners(Point(0, 0), Point(w, 0), Point(w, h), Point(0, h))


def _detection(w, h):
    return DetectionResult(film_area=None, image_area=_quad(w, h), confidence=1.0)


def test_normal_ratio():
    result = classify_frame_type(_detection(1500, 1000))
    assert result.frame_type == FrameType.NORMAL


def test_half_ratio():
    result = classify_frame_type(_detection(1333, 1000))
    assert result.frame_type == FrameType.HALF


def test_panorama_ratio():
    result = classify_frame_type(_detection(2700, 1000))
    assert result.frame_type == FrameType.PANORAMA


def test_unknown_ratio():
    result = classify_frame_type(_detection(1000, 1000))
    assert result.frame_type == FrameType.UNKNOWN
    assert result.confidence == 0.0


def test_no_image_area_is_unknown():
    detection = DetectionResult(film_area=None, image_area=None, confidence=0.0)
    result = classify_frame_type(detection)
    assert result.frame_type == FrameType.UNKNOWN
