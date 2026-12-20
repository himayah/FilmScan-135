import numpy as np
import pytest

from filmscan.imaging.film_area_detector import detect_film_area


def _synthetic_frame(h=600, w=800):
    img = np.full((h, w, 3), 0.9, dtype=np.float32)
    img[50:550, 100:700] = 0.15
    img[120:480, 150:650] = 0.6
    return img


def test_detects_film_and_image_area():
    result = detect_film_area(_synthetic_frame())
    assert result.confidence > 0.9
    assert result.film_area is not None
    assert result.image_area is not None

    film_x = [p[0] for p in result.film_area.as_list()]
    film_y = [p[1] for p in result.film_area.as_list()]
    assert min(film_x) == pytest.approx(100, abs=3)
    assert max(film_x) == pytest.approx(700, abs=3)
    assert min(film_y) == pytest.approx(50, abs=3)
    assert max(film_y) == pytest.approx(550, abs=3)

    image_x = [p[0] for p in result.image_area.as_list()]
    image_y = [p[1] for p in result.image_area.as_list()]
    assert min(image_x) == pytest.approx(150, abs=3)
    assert max(image_x) == pytest.approx(650, abs=3)
    assert min(image_y) == pytest.approx(120, abs=3)
    assert max(image_y) == pytest.approx(480, abs=3)


def test_blank_image_returns_zero_confidence():
    blank = np.full((600, 800, 3), 0.5, dtype=np.float32)
    result = detect_film_area(blank)
    assert result.confidence == 0.0
    assert result.film_area is None
    assert result.image_area is None
