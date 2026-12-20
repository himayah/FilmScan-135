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


def test_rotated_90_shifts_corner_labels():
    quad = QuadCorners(Point(0, 0), Point(10, 0), Point(10, 20), Point(0, 20))
    rotated = quad.rotated_90()
    assert rotated.top_left == Point(0, 20)
    assert rotated.top_right == Point(0, 0)
    assert rotated.bottom_right == Point(10, 0)
    assert rotated.bottom_left == Point(10, 20)


def test_rotated_90_corners_rotate_output_content():
    """フィルム領域検出が長辺・短辺の向きを取り違えて自動判別した場合に、台形補正後の
    出力が判型と矛盾した向き（パーフォレーションが短辺側に来る等）になってしまう
    不具合への対処。`QuadCorners.rotated_90()`を適用した四隅で補正すると、
    出力画素が1つ分ずれた（90度回転した）ものになることを確認する。"""
    quad = _quad(800, 800)
    img = np.zeros((800, 800, 3), dtype=np.float32)
    img[:400, :400] = (1, 0, 0)  # 元画像の左上＝赤
    img[:400, 400:] = (0, 1, 0)  # 元画像の右上＝緑
    img[400:, 400:] = (0, 0, 1)  # 元画像の右下＝青
    img[400:, :400] = (1, 1, 0)  # 元画像の左下＝黄

    rotated_quad = quad.rotated_90()
    out = apply_geometric_correction(
        img, rotated_quad, FrameType.UNKNOWN, rotation_angle=0.0,
        mirror_mode=MirrorMode.NONE, long_edge_px=400,
    )

    # 回転前の補正結果は左上=赤・右上=緑・右下=青・左下=黄（恒等変換相当）だが、
    # rotated_90()適用後は各領域の対応が1つ分ずれ、左上=黄・右上=赤・右下=緑・左下=青になる。
    assert np.allclose(out[100, 100], (1, 1, 0))  # 左上＝黄
    assert np.allclose(out[100, 300], (1, 0, 0))  # 右上＝赤
    assert np.allclose(out[300, 300], (0, 1, 0))  # 右下＝緑
    assert np.allclose(out[300, 100], (0, 0, 1))  # 左下＝青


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
