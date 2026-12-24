"""ロール値と、置いた向きの判別(設計書4.6)。画像は使わない"""

from dataclasses import replace

import numpy as np
import pytest
from film import GOOD_LATTICE, failed, solo

from filmscan135.imaging import constants as C
from filmscan135.imaging.lattice import wrap
from filmscan135.imaging.roll import compute_roll, turned_roll

TOP, BOTTOM = 1.55, 26.35  # 180度回すと 1.82、26.62 になる


def roll_of(phi, n=8, turned=(), **kw):
    """中心の位置を孔の間隔ずつ変え、0.05mmほどばらつかせたロール"""
    jitter = np.random.default_rng(0).normal(0, 0.05, n)
    return [solo(f"{i}.png", phi + (i % 5 - 2) * C.PITCH + jitter[i], TOP, BOTTOM, turned=i in turned, **kw)
            for i in range(n)]


@pytest.mark.parametrize("phi", [0.0, 0.1, 1.0, 2.2, 2.375, 3.0, 4.7])
def test_values(phi):
    r = compute_roll(roll_of(phi))
    assert abs(wrap(r.phi - phi)) < 0.1 and 0 <= r.phi < C.PITCH
    assert (r.width, r.top, r.bottom) == pytest.approx((36.9, TOP, BOTTOM))
    assert (r.n_frames, r.turned, r.mixed) == (8, (), ())


@pytest.mark.parametrize("phi", [0.0, 0.6, 1.0, 2.2, 2.375, 3.0, 4.2])
@pytest.mark.parametrize("turned", [(1,), (0, 3, 6)])
def test_turned_frames(phi, turned):
    """位相が 0 や 2.375 に近く、位相では区別できないときも、上下辺で見分ける"""
    r = compute_roll(roll_of(phi, turned=turned))
    assert r.turned == tuple(f"{i}.png" for i in turned)
    assert abs(wrap(r.phi - phi)) < 0.1
    assert (r.top, r.bottom) == pytest.approx((TOP, BOTTOM))
    assert r.mixed == ()


def test_majority_is_the_base():
    """逆向きの方が多ければ、そちらを基準にする"""
    r = compute_roll(roll_of(1.0, turned=(0, 1, 2, 4, 5, 7)))
    assert r.turned == ("3.png", "6.png")
    assert abs(wrap(r.phi - -1.0)) < 0.1
    assert (r.top, r.bottom) == pytest.approx((C.ROW_GAP - BOTTOM, C.ROW_GAP - TOP))


def test_order_does_not_matter():
    items = roll_of(1.0, turned=(0, 5))
    a, b = compute_roll(items), compute_roll(items[::-1])
    assert a == replace(b, turned=b.turned[::-1])


def test_turned_roll_twice_is_identity():
    r = compute_roll(roll_of(1.0))
    back = turned_roll(turned_roll(r))
    assert (back.phi, back.top, back.bottom) == pytest.approx((r.phi, r.top, r.bottom))
    assert turned_roll(replace(r, phi=None)).phi is None


@pytest.mark.parametrize("n, reported", [(1, ()), (2, ("0.png", "1.png"))])
def test_mixed_film(n, reported):
    """位相が1.5mm違うコマ。1枚では知らせず、2枚で知らせる。基準の値は動かない"""
    items = roll_of(1.0, n=10)
    items[:n] = [solo(a.frame_id, a.box0.center + 1.5, TOP, BOTTOM) for a in items[:n]]
    r = compute_roll(items)
    assert r.mixed == reported
    assert abs(wrap(r.phi - 1.0)) < 0.1


def test_scattered_phase_is_not_used():
    items = [solo(f"{i}.png", i * 0.5, TOP, BOTTOM) for i in range(8)]
    r = compute_roll(items)
    assert r.phi is None and r.n_frames == 8
    assert (r.top, r.bottom) == pytest.approx((TOP, BOTTOM))


UNUSABLE = {
    "縁が弱い": dict(score=0.29),
    "次点と差がない": dict(margin=0.5),
    "残差が大きい": dict(lattice=replace(GOOD_LATTICE, rms_mm=0.16)),
    "剪断が大きい": dict(lattice=replace(GOOD_LATTICE, shear_deg=6.1)),
}


@pytest.mark.parametrize("why", UNUSABLE)
def test_unusable_frames_are_not_the_base(why):
    items = roll_of(1.0, n=4) + [solo(f"x{i}.png", 3.0, TOP, BOTTOM, width=36.3, **UNUSABLE[why]) for i in range(4)]
    r = compute_roll(items)
    assert r.n_frames == 4
    assert abs(wrap(r.phi - 1.0)) < 0.1 and r.width == pytest.approx(36.9)


def test_too_few_frames():
    r = compute_roll(roll_of(1.0, n=2) + [failed("f.png")])
    assert (r.phi, r.width, r.top, r.bottom, r.n_frames) == (None, 36.9, 1.60, 26.45, 2)
    # 上下辺だけは、確かなコマが3つあれば使う
    r = compute_roll(roll_of(1.0, n=2) + [solo("w.png", 3.0, TOP, BOTTOM, score=0.1)])
    assert r.phi is None and (r.top, r.bottom) == pytest.approx((TOP, BOTTOM))
    assert compute_roll([]).n_frames == 0


def test_weak_top_and_bottom():
    """上下辺の分かるコマが3つ未満なら、既定値を使う"""
    items = roll_of(1.0, n=6, tb_score=0.4)
    items[:2] = roll_of(1.0, n=2)
    r = compute_roll(items)
    assert (r.top, r.bottom) == (1.60, 26.45)
    assert abs(wrap(r.phi - 1.0)) < 0.1 and r.n_frames == 6
