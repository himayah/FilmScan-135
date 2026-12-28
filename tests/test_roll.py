"""ロール値と、置いた向きの判別(設計書4.6)。画像は使わない"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from film import GOOD_LATTICE, failed, solo

from filmscan135.imaging import constants as C
from filmscan135.imaging.lattice import wrap
from filmscan135.imaging.roll import compute_roll, mixed_film, turned_roll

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
    assert r.mixed == reported and mixed_film(r) == bool(reported)
    assert abs(wrap(r.phi - 1.0)) < 0.1


def test_scattered_phase_is_not_used():
    items = [solo(f"{i}.png", i * 0.5, TOP, BOTTOM) for i in range(8)]
    r = compute_roll(items)
    assert r.phi is None and r.n_frames == 8
    assert (r.top, r.bottom) == pytest.approx((TOP, BOTTOM))
    # 別のフィルムを疑って知らせる。どのコマかは分からないので、名前は挙げない
    assert mixed_film(r) and r.mixed == ()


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
    assert not mixed_film(r)  # 基準が足りないだけなら、別のフィルムとは言わない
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


# ---------------------------------------------------------------- 参照実装との比較


def random_roll(seed):
    """向き、位相のばらつき、別のフィルム、弱い縁を混ぜたロール"""
    g = np.random.default_rng(seed)
    n, phi = int(g.integers(3, 14)), g.uniform(0, C.PITCH)
    spread, turned, mixed = g.choice([0.03, 0.1, 0.3, 0.6, 1.5]), g.choice([0, 0.2, 0.5, 0.6, 0.8]), g.random() < 0.3
    top, bottom = 1.60 + g.normal(0, 0.1), 26.45 + g.normal(0, 0.1)
    items = []
    for i in range(n):
        center = phi + g.integers(-2, 3) * C.PITCH + g.normal(0, spread) + (1.5 if mixed and g.random() < 0.4 else 0)
        items.append(solo(f"{i}.png", center, top + g.normal(0, 0.04), bottom + g.normal(0, 0.04),
                          width=36.9 + g.normal(0, 0.1), score=g.choice([0.9, 0.2], p=[0.85, 0.15]),
                          tb_score=g.choice([0.9, 0.4], p=[0.7, 0.3]), turned=g.random() < turned))
    return items


def for_reference(a):
    b = a.box0
    e = {k: dict(pos=x.pos, tilt=x.tilt, bow=x.bow, s=x.score) for k, x in zip("LRTB", (b.left, b.right, b.top, b.bottom))}
    return dict(path=a.frame_id, info=dict(rms=a.lattice.rms_mm, shear=a.lattice.shear_deg, gaps=a.gaps), e0=e,
                c0=dict(score=a.coarse_margin, alt=0.0))


def test_same_as_reference(reference):
    """位相が散らばって4回で収束しないロールも含めて、参照実装と同じ値になる。

    7332、10606、12080 は、基準を反転した回に中央値を求め直すかどうかで結果が変わる例
    """
    seen = set()
    for seed in (*range(1500), 7332, 10606, 12080):
        items = random_roll(seed)
        g = np.random.default_rng(seed)
        widths, spread = g.uniform(1.0, 1.7), g.choice([0.03, 0.1, 0.3])
        items = [replace(a, gaps=tuple(widths + g.normal(0, spread, g.integers(0, 3)))) for a in items]
        r, v = compute_roll(items), reference.roll_values([for_reference(a) for a in items])
        got = (r.phi, r.width, r.top, r.bottom, r.width_sd, r.phase_sd, r.gap)
        assert got == pytest.approx([v[k] for k in ("phi", "W", "T", "B", "W_sd", "phi_sd", "gap")]), seed
        names = [tuple(Path(x).stem for x in t) for t in (r.turned, r.mixed)]
        assert names == [tuple(v["rev"]), tuple(v["mixed"])], seed
        seen.add((r.phi is None, bool(r.turned), mixed_film(r), r.gap is None))
    assert len(seen) >= 11  # この試験が、いろいろな場合を作れていること
