import numpy as np

from filmscan.core.models import FrameType, MirrorMode, Point, QuadCorners
from filmscan.imaging.geometry import apply_geometric_correction, determine_output_size


def _quad(w, h):
    return QuadCorners(Point(0, 0), Point(w, 0), Point(w, h), Point(0, h))


def test_normal_frame_uses_fixed_aspect_ratio():
    result = determine_output_size(_quad(1000, 600), FrameType.NORMAL, 2000)
    assert result.width == 2000
    assert result.height == 1333  # 2000 / (36/24)


def test_panorama_uses_measured_shape_not_fixed_ratio():
    """詳細設計書レビューで修正されたバグ：パノラマは固定比率を強制せず、
    実測形状（UNKNOWNと同じ扱い）に従わなければならない。"""
    quad = _quad(1000, 600)
    panorama_result = determine_output_size(quad, FrameType.PANORAMA, 2000)
    unknown_result = determine_output_size(quad, FrameType.UNKNOWN, 2000)
    assert panorama_result.height == unknown_result.height
    assert panorama_result.height == 1200  # 2000 / (1000/600)


def test_mirror_horizontal_swaps_left_right():
    quad = _quad(1000, 600)
    img = np.zeros((600, 1000, 3), dtype=np.float32)
    img[:, :500] = (1, 0, 0)
    img[:, 500:] = (0, 0, 1)

    out = apply_geometric_correction(
        img, quad, FrameType.UNKNOWN, rotation_angle=0.0, mirror_mode=MirrorMode.HORIZONTAL,
        long_edge_px=1000,
    )
    assert np.allclose(out[300, 10], (0, 0, 1))
    assert np.allclose(out[300, -10], (1, 0, 0))


def test_no_mirror_preserves_orientation():
    quad = _quad(1000, 600)
    img = np.zeros((600, 1000, 3), dtype=np.float32)
    img[:, :500] = (1, 0, 0)
    img[:, 500:] = (0, 0, 1)

    out = apply_geometric_correction(
        img, quad, FrameType.UNKNOWN, rotation_angle=0.0, mirror_mode=MirrorMode.NONE,
        long_edge_px=1000,
    )
    assert np.allclose(out[300, 10], (1, 0, 0))
    assert np.allclose(out[300, -10], (0, 0, 1))
