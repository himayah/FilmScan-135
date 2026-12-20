import numpy as np
import pytest

from filmscan.imaging.film_area_detector import detect_film_area
from synth import make_synthetic_film_strip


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


def test_detects_main_frame_in_multi_frame_strip():
    """実機の撮影画像では、フィルムストリップが撮影画像の上下いっぱいに写り、
    隣接コマが部分的に写り込む（論点D6、12章参照）。この撮影スタイルを模した
    合成画像から、画像中央に最も近い1コマ分を正しく検出できることを確認する。"""
    strip = make_synthetic_film_strip(tilt_deg=3.0, seed=1)
    result = detect_film_area(strip.pixels)

    assert result.confidence > 0.8
    assert result.film_area is not None
    assert result.image_area is not None

    expected_y0, expected_y1 = strip.main_frame_y_range
    film_y = [p[1] for p in result.film_area.as_list()]
    assert min(film_y) == pytest.approx(expected_y0, abs=15)
    assert max(film_y) == pytest.approx(expected_y1, abs=15)

    expected_x0, expected_x1 = strip.main_frame_x_range
    image_x = [p[0] for p in result.image_area.as_list()]
    assert min(image_x) == pytest.approx(expected_x0, abs=40)
    assert max(image_x) == pytest.approx(expected_x1, abs=40)


def test_detects_main_frame_without_tilt():
    strip = make_synthetic_film_strip(tilt_deg=0.0, num_frames=2, seed=2)
    result = detect_film_area(strip.pixels)

    assert result.confidence > 0.8
    assert result.film_area is not None
    assert result.image_area is not None
