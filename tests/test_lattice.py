"""送り穴の格子(設計書4.2、11.1)"""

from dataclasses import replace

import cv2
import numpy as np
import pytest
import synth
from synth import PITCH, ROW_GAP, Scene

from filmscan135.core.exceptions import LatticeError
from filmscan135.imaging.constants import MEASURE_R
from filmscan135.imaging.lattice import _measure_clipped, _measure_hole, film_to_px, fit_lattice, px_to_film, wrap

BENT = dict(tilt=(0.02, -0.015), curl_mm=0.25, bow_mm=0.3)


def hole_errors(s: Scene, m, to_scene_px=lambda q: q, margin_mm: float = 0) -> np.ndarray:
    """求めた写像の、孔の位置の誤差 [mm]。中心が写真の端から margin_mm 以上離れた孔だけを見る。

    写像で孔を写真に写し、正しい対応で戻す。原点は孔の整数個分ずれてよく、180度の違いもよい。
    2列の対応の誤りや鏡像は、大きな誤差になる。
    """
    grid = np.array([(i * PITCH, r * ROW_GAP) for i in range(-9, 10) for r in (0, 1)], float)
    q = to_scene_px(film_to_px(m, grid))
    w, h = s.size
    k = margin_mm * s.ppm
    seen = (q.min(1) > k) & (q[:, 0] < w - 1 - k) & (q[:, 1] < h - 1 - k)
    seen &= (grid[:, 0] >= m.u_range[0]) & (grid[:, 0] <= m.u_range[1])  # 測った範囲の外は外挿
    assert seen.sum() >= 6
    grid, back = grid[seen], s.truth.to_film(q[seen])
    results = []
    for expect in (grid, np.array([0, ROW_GAP]) - grid):
        shift = PITCH * np.round(np.median(back[:, 0] - expect[:, 0]) / PITCH)
        results.append(np.hypot(*(back - expect - [shift, 0]).T))
    return min(results, key=np.max)


def is_rotation(m) -> bool:
    o, a, b = film_to_px(m, [[0, 14], [5, 14], [0, 19]])
    return np.linalg.det([a - o, b - o]) > 0


@pytest.mark.parametrize("bent", [False, True], ids=["平ら", "反りと台形"])
@pytest.mark.parametrize("angle", [0, 3, 90, 177, 270])
def test_hole_positions(angle, bent):
    size = (1800, 2400) if angle in (90, 270) else (2400, 1800)
    s = Scene(size=size, angle=angle, light=0.1, **(BENT if bent else {}))
    m, info = fit_lattice(synth.render(s))
    # 周囲まで写っている孔は0.02mm。写真の端に近い孔は、内側の1辺だけで測ることがあり、精度が落ちる
    assert hole_errors(s, m, margin_mm=MEASURE_R).max() < 0.02
    assert hole_errors(s, m).max() < 0.05
    assert is_rotation(m)
    assert info.vertical == (angle in (90, 270))
    assert info.px_per_mm == pytest.approx(40, rel=0.02)
    assert info.rms_mm < 0.02
    assert info.n_holes >= 20
    if bent:
        assert info.rms_h_mm > 2 * info.rms_mm  # 多項式の補正が効いている


@pytest.mark.parametrize("angle", [-8, -6, 6, 8])
@pytest.mark.parametrize("hide", ["上の列の端", "下の列の端", "両方の端"])
def test_row_shift(angle, hide):
    """傾きが約4.8度を超えると、2列の番号は1つずれて付く。端の孔が隠れていても直せること"""
    s = Scene(size=(2400, 2100), angle=angle)
    seen = synth.visible_holes(s, margin_px=60)
    ends = {r: sorted(i for i, row in seen if row == r) for r in (0, 1)}
    hidden = {"上の列の端": [(ends[0][0], 0), (ends[0][1], 0)],
              "下の列の端": [(ends[1][0], 1)],
              "両方の端": [(ends[0][-1], 0), (ends[1][0], 1)]}[hide]
    s = Scene(size=(2400, 2100), angle=angle, hidden=tuple(hidden))
    m, info = fit_lattice(synth.render(s))
    assert info.row_shift != 0  # この試験が、ずれる配置を作れていること
    assert hole_errors(s, m).max() < 0.02
    assert info.shear_deg < 1


@pytest.mark.parametrize("angle", [0, 180, 90, 270])
@pytest.mark.parametrize("side", [-1, 1])
def test_clipped_row(angle, side):
    """片側の列が、写真の端で孔の半分ほど切れている"""
    long_mm, wide_mm = 58, 36
    size = (wide_mm * 40, long_mm * 40) if angle in (90, 270) else (long_mm * 40, wide_mm * 40)
    shift = side * (wide_mm / 2 - ROW_GAP / 2)  # 片側の列の中心が、ちょうど写真の端に来る
    s = Scene(size=size, angle=angle, offset_mm=(0, shift))
    m, info = fit_lattice(synth.render(s))
    assert hole_errors(s, m).max() < 0.03
    assert is_rotation(m)
    assert info.n_holes >= 16
    assert info.shear_deg < 1


@pytest.mark.parametrize("measure", [lambda g, m, u, row: _measure_hole(g, m, u, row * ROW_GAP), _measure_clipped],
                         ids=["全部写っている孔", "内側の辺だけで測る孔"])
@pytest.mark.parametrize("row", [0, 1])
@pytest.mark.parametrize("side", [-1, 1])
def test_surround_outside_the_photo(side, row, measure):
    """孔は写っているが、片側の周囲が写真の外に出る。外の黒を周囲の明るさに混ぜると、
    明るいフィルムでは孔の縁を見失う。写真を切る前と同じ位置に測れること"""
    img = synth.render(Scene())
    img = cv2.GaussianBlur(255 - (255 - img) // 2, (0, 0), 3)  # 未露光部が孔の明るさに近く、縁がぼけた写真
    m, _ = fit_lattice(img)
    u = side * 3 * PITCH
    x = round(film_to_px(m, [(u + side * 1.6, ROW_GAP / 2)])[0, 0])
    cut = (img[:, :x], m) if side > 0 else (img[:, x:], replace(m, H=np.array([[1, 0, -x], [0, 1, 0], [0, 0, 1]]) @ m.H))
    assert measure(*cut, u, row) == pytest.approx(measure(img, m, u, row), abs=0.005)


@pytest.fixture(scope="module")
def full_size():
    s = Scene(size=(4032, 3024), ppm=70, angle=1.5, **BENT)
    return s, synth.render(s)


@pytest.mark.parametrize("scale", [0.35, 0.5, 1, 1.42, 2])
def test_scale(full_size, scale):
    s, img = full_size
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    small = img if scale == 1 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=how)
    m, info = fit_lattice(small)
    fx, fy = small.shape[1] / img.shape[1], small.shape[0] / img.shape[0]
    err = hole_errors(s, m, lambda q: (q + 0.5) / [fx, fy] - 0.5)
    assert err.max() < 0.03
    assert info.px_per_mm == pytest.approx(70 * scale, rel=0.02)


def _failures():
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, (900, 1200), np.uint8)
    blobs = cv2.GaussianBlur(noise, (0, 0), 12)
    blobs = cv2.normalize(blobs, None, 0, 255, cv2.NORM_MINMAX)
    square = np.full((1800, 2400), 100, np.uint8)
    for x in range(200, 2200, 300):  # 孔に似た形が、格子にならずに並ぶ
        cv2.rectangle(square, (x, 300 + x // 3), (x + 110, 300 + x // 3 + 80), 240, -1)
    return {"黒": np.zeros((1800, 2400), np.uint8), "白": np.full((1800, 2400), 255, np.uint8),
            "ノイズ": noise, "まだら": blobs, "四角の列": square, "とても小さい": noise[:10, :10]}


@pytest.mark.parametrize("name", _failures())
def test_no_holes(name):
    with pytest.raises(LatticeError):
        fit_lattice(_failures()[name])


def test_one_row_only():
    """片側の列しか写っていない写真は、位置を決めずに失敗とする"""
    s = Scene(size=(2400, 1000), offset_mm=(0, -10))
    with pytest.raises(LatticeError):
        fit_lattice(synth.render(s))


def test_input_not_modified():
    img = synth.render(Scene())
    before = img.copy()
    fit_lattice(img)
    assert np.array_equal(img, before)


def test_polynomial_is_clamped_outside_measured_range():
    s = Scene(**BENT)
    m, _ = fit_lattice(synth.render(s))
    lo, hi = m.u_range
    h_only = type(m)(m.H, None, m.u_range)
    extra = lambda u: film_to_px(m, [[u, 5]]) - film_to_px(h_only, [[u, 5]])
    assert np.allclose(extra(hi), extra(hi + 20))
    assert np.allclose(extra(lo), extra(lo - 20))


def test_px_to_film_is_the_inverse():
    s = Scene(angle=93, size=(1800, 2400), **BENT)
    m, _ = fit_lattice(synth.render(s))
    assert m.coef is not None
    uv = np.array([(u, v) for u in np.linspace(-28, 28, 9) for v in np.linspace(-3, 31, 5)])
    assert np.abs(px_to_film(m, film_to_px(m, uv)) - uv).max() < 1e-6


def test_wrap():
    assert np.allclose(wrap(np.array([0, 1, PITCH, PITCH + 1, -1, 3 * PITCH - 0.5])), [0, 1, 0, 1, -1, -0.5])
