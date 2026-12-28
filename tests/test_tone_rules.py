"""階調の細かい規則(設計書4.9、5.4)。位置と明るさを決めた帯を直接渡す。

実写の回帰テストでも確かめているが、写真のない環境でも規則の抜けに気づけるように
"""

from dataclasses import replace

import film
import numpy as np
import pytest
from PIL import Image

from filmscan135.core.models import DisplayStrip, ToneParams, ToneSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging import tone
from filmscan135.imaging.render import render_preview, render_quad, shrink_strip
from filmscan135.imaging.strip import V0, V1

BOX = film.solo("a", 1.0).box0  # 左右 -17.45、19.45、上下 1.60、26.45
LEFT, RIGHT = BOX.left.pos, BOX.right.pos
U = -29 + (np.arange(58 * 40) + 0.5) / 40
V = V0 + (np.arange(round((V1 - V0) * 40)) + 0.5) / 40
BASE = -1.0


def strip(change=lambda x, u, v: x, noise=0.0):
    """未露光部が BASE、像がその1.2下の帯。change で書き換える"""
    u, v = np.meshgrid(U, V)
    x = np.full(u.shape, BASE)
    x[(u > LEFT) & (u < RIGHT) & (v > 1.6) & (v < 26.45)] -= 1.2
    x = change(x, u, v) + np.random.default_rng(0).normal(0, noise, u.shape)
    return DisplayStrip(-29.0, x.astype(np.float32), np.empty((0, 0, 3), np.uint8))


def blocks(seed=0):
    """1mm四方ごとの乱数 0〜1"""
    r = np.random.default_rng(seed).random((60, 40))
    return lambda u, v: r[(u + 29).astype(int), (v + 5).astype(int)]


def base_at(d, u):
    p = tone.measure_tone(d, BOX)
    assert p.surface is not None
    return tone.base_level(p, np.full(5, u), np.linspace(3, 25, 5))


def test_samples_beside_the_edge_of_the_photo_are_not_used():
    d = strip(lambda x, u, v: np.where(u < LEFT - 0.6, C.OUTSIDE, x))  # 左の標本の、外側の一部が写っていない

    def beside(d, u):
        return np.isclose(tone._base_samples(d, BOX)[:, 0], u).sum()

    assert (beside(d, LEFT - 0.55), beside(d, RIGHT + 0.55)) == (0, 24)
    assert beside(strip(), LEFT - 0.55) == 24


@pytest.mark.parametrize("side", [-1, 1])
def test_light_beyond_the_film_end_is_not_the_base(side):
    """縁のすぐ外に切り口があり、標本の位置に透過光が入る。未露光部とみなすと、面が傾いて濃度がずれる"""
    end = (LEFT if side < 0 else RIGHT) + side * 0.45
    bright = strip(lambda x, u, v: np.where(side * (u - end) > 0, BASE + 1.1, x))
    known = replace(bright, film=(end, np.inf) if side < 0 else (-np.inf, end))
    at = np.linspace(LEFT + 1, RIGHT - 1, 7)

    def error(d):
        p = tone.measure_tone(d, BOX)
        return max(np.abs(tone.base_level(p, at, np.full(7, v)) - BASE).max() for v in (4.0, 14.0, 24.0))

    assert error(bright) > 0.1  # この試験が、ずれる条件を作れていること
    assert error(known) < 0.01
    assert tone.measure_tone(known, BOX).lo == pytest.approx(1.2 / np.log(10), abs=0.01)  # 像の濃度


def test_base_seen_only_in_one_column():
    """右の縁の外だけが未露光部で、標本が1列に並ぶ。左右の傾きを丸め誤差で決めずに、面をやめる"""
    def only_right(x, u, v):
        return np.where((u > RIGHT) & (v > 1.6) & (v < 26.45), BASE, x - 1.0)

    d = strip(only_right)
    q = tone._base_samples(d, BOX)
    assert len(np.unique(q[q[:, 2] > BASE - C.BASE_SPAN, 0])) == 1  # この試験が、その条件を作れていること
    p = tone.measure_tone(d, BOX)
    assert p.surface is None and p.flat_level == pytest.approx(BASE - 2.2, abs=0.01)  # コマの中の、いちばん明るい所


def test_fogged_side_is_not_the_base():
    """左半分が大きくかぶっている。未露光部とみなすのは、右側だけ"""
    d = strip(lambda x, u, v: x - 0.6 * (u < 0))
    assert base_at(d, 18.0) == pytest.approx(BASE, abs=0.01)
    assert base_at(d, -15.0) == pytest.approx(BASE, abs=0.03)


def test_scattered_samples_fall_back_to_a_constant():
    """標本がばらばらなら、面をやめて、コマの中の99.5%点を基準にする"""
    r = blocks(2)

    def scatter(x, u, v):
        return np.where(x < BASE - 1, x, x - 0.3 * (r(u, v) > 0.4))

    p = tone.measure_tone(strip(scatter), BOX)
    assert p.surface is None
    assert p.flat_level == pytest.approx(BASE - 1.2, abs=0.01)
    d = strip(lambda x, u, v: np.where((u > 0) & (u < 1) & (v > 3) & (v < 25), BASE - 0.5,  # 像の2.4%が明るい
                                       scatter(x, u, v)))
    assert tone.measure_tone(d, BOX).flat_level == pytest.approx(BASE - 0.5, abs=0.01)


def test_too_few_samples_fall_back_to_a_constant():
    """左右の未露光部が写っておらず、孔の間も暗い"""
    def dark(x, u, v):
        x = np.where((u < LEFT - 0.2) | (u > RIGHT + 0.2), C.OUTSIDE, x)
        return np.where(((v < 1.5) | (v > 26.6)) & (np.abs(u) > 8), BASE - 2, x)

    assert tone.measure_tone(strip(dark), BOX).surface is None


def test_dark_samples_do_not_pull_the_base_down():
    """像やかぶりが混じった標本は、必ず暗い側に外れる。同じ数だけ明るい側に外れたときより、影響が小さい"""
    r = blocks(2)

    def error(shift):
        d = strip(lambda x, u, v: x + shift * (r(u, v) > 0.5))
        return np.abs(base_at(d, 1.0) - BASE).mean()

    assert error(-0.12) < error(0.12) - 0.01


def test_curvature_is_held_back_where_there_is_no_sample():
    """標本が右側にしかないとき、わずかなばらつきから左側を大きく曲げない"""
    r = blocks(4)
    d = strip(lambda x, u, v: np.where(u < 8, x - 0.6, x - 0.1 * r(u, v)))
    assert np.abs(base_at(d, -12.0) - (BASE - 0.05)).max() < 0.05


def test_base_level_is_limited():
    p = ToneParams((BASE, 1.0, 0.0, 0.0, 0.0, 0.0), 0.0, BASE, 0.0, 0.0, 1.0, 1.0)
    got = tone.base_level(p, np.array([-40.0, 0.0, 40.0]), np.full(3, C.ROW_GAP / 2))
    assert got == pytest.approx([BASE - 0.35, BASE, BASE + 0.15])


def test_rim_does_not_decide_the_range():
    d = np.random.default_rng(0).uniform(0.3, 1.2, (400, 600))
    whole = tone.density_range(d)
    d[:10] = d[-10:] = 3.0  # 周辺の2.5%
    d[:, :15] = d[:, -15:] = 0.0
    assert tone.density_range(d) == pytest.approx(whole, abs=0.01)


def test_preview_averages_the_grain():
    d = strip(noise=0.3)
    p = ToneParams(None, 0.0, 0.0, BASE, 0.0, 1.0, 1.0)
    fine, small = (render_preview(d, BOX, p, ToneSettings(), False, n)[20:-20, 20:-20] for n in (1476, 369))
    assert small.std() < fine.std() / 3 and small.mean() == pytest.approx(fine.mean(), abs=0.01)


@pytest.mark.parametrize("perforation", [False, True])
@pytest.mark.parametrize("shrunk", [False, True])
def test_no_white_line_at_the_border_of_the_photo(shrunk, perforation):
    """写真の外との境目で混ざった値を、とても濃い像(白)として描かない。帯を作るときと、描くときの両方で混ざる"""
    def change(x, u, v):
        cut = LEFT + 3 + 0.05 * v  # 少し斜め。縮めた帯の画素との、どちらのずれ方も作る
        return np.where(u < cut, C.OUTSIDE, np.where(u < cut + 0.025, BASE - 6, x))  # 隣の1列は、外と混ざった値

    d = strip(change)
    p = ToneParams(None, 0.0, 0.0, BASE, 0.0, 1.0, 1.0)
    out = render_preview(shrink_strip(d) if shrunk else d, BOX, p, ToneSettings(), perforation, 1480)
    image = 1.2 / np.log(10)  # 像の明るさ
    if perforation:
        image = (1 - C.PERF_BLACK) * image + C.PERF_BLACK
    assert out.max() < image + 0.02
    assert (out[:, :20] == 0).all()  # 外は黒
    assert np.median(out) == pytest.approx(image, abs=0.01)  # 像は残る


def test_quad_is_based_on_the_brightest_part(tmp_path):
    """四隅の指定では、切り出した中で最も明るい所(未露光部)を黒の基準にする"""
    x = np.full((300, 450), 60, np.uint8)
    x[:, :225] = 90
    x[:60, :60] = 140  # 未露光部。全体の2.7%
    p = tmp_path / "a.png"
    Image.fromarray(x).save(p)
    out = render_quad(p, [(0, 0), (449, 0), (449, 299), (0, 299)], ToneSettings())
    assert out[30, 30] < 1e-3 and 0.2 < out[200, 100] < out[200, 350] - 0.2
