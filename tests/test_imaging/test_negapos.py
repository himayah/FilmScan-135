import numpy as np
import pytest

from filmscan.core.models import ColorCorrectionParams, ColorType, InvertMode
from filmscan.imaging.negapos import apply_negapos_conversion


def test_none_mode_returns_unchanged():
    pixels = np.array([[[0.5, 0.3, 0.2]]], dtype=np.float32)
    out = apply_negapos_conversion(pixels, ColorType.COLOR, InvertMode.NONE, ColorCorrectionParams())
    assert np.array_equal(out, pixels)


def test_simple_invert():
    pixels = np.array([[[0.5, 0.3, 0.2]]], dtype=np.float32)
    out = apply_negapos_conversion(pixels, ColorType.COLOR, InvertMode.SIMPLE, ColorCorrectionParams())
    assert out[0, 0, 0] == pytest.approx(0.5)
    assert out[0, 0, 1] == pytest.approx(0.7)
    assert out[0, 0, 2] == pytest.approx(0.8)


def test_film_base_invert_color():
    pixels = np.array([[[0.5, 0.3, 0.2]]], dtype=np.float32)
    params = ColorCorrectionParams(film_base_rgb=(0.9, 0.55, 0.3))
    out = apply_negapos_conversion(pixels, ColorType.COLOR, InvertMode.FILM_BASE, params)
    assert out[0, 0, 0] == pytest.approx(1 - 0.5 / 0.9, abs=1e-5)
    assert out[0, 0, 1] == pytest.approx(1 - 0.3 / 0.55, abs=1e-5)
    assert out[0, 0, 2] == pytest.approx(1 - 0.2 / 0.3, abs=1e-5)


def test_film_base_invert_monochrome():
    pixels = np.array([[[0.7, 0.7, 0.7]]], dtype=np.float32)
    out = apply_negapos_conversion(
        pixels, ColorType.MONOCHROME, InvertMode.FILM_BASE, ColorCorrectionParams()
    )
    assert out[0, 0, 0] == pytest.approx(0.3, abs=1e-5)
