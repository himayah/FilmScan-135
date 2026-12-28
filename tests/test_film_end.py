"""フィルムの切り口(設計書4.3、4.7)。短冊の端のコマで、切り口をコマの縁と間違えない"""

import logging
from dataclasses import replace

import numpy as np
import pytest
import synth
from film import Film, analysis, ln_strip
from PIL import Image

from filmscan135.core.models import Confidence, EdgeCurve, EdgeSource, FrameSettings, RollValues, ToneSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging import pipeline as P
from filmscan135.imaging.film_end import WHOLE, cover_film_ends
from filmscan135.imaging.frame_finder import coarse, refine_lr
from filmscan135.imaging.pipeline import analyze, decide
from filmscan135.imaging.render import load_linear, make_display_strip, render_export, render_full
from filmscan135.imaging.tone import measure_tone

HIGH, ESTIMATED, REVIEW = Confidence.HIGH, Confidence.ESTIMATED, Confidence.REVIEW
SIDES = [-1, 1]
LIGHT = 0.5  # 透過光と未露光部の差
ROLL = RollValues(phi=1.0, width=36.9, top=1.60, bottom=26.45, n_frames=8)


def cut_film(side, distance, **kw):
    """片側の縁から distance の所で切ったフィルム。負なら、コマの途中で切れている"""
    f = Film(light=LIGHT, **kw)
    end = f.center + side * (f.width / 2 + distance)
    return replace(f, ends=(end, np.inf) if side < 0 else (-np.inf, end))


def lr_errors(d, f):
    return np.abs([d.box.left.mid - (f.center - f.width / 2), d.box.right.mid - (f.center + f.width / 2)])


def at_end(side):
    return P.LEFT_AT_END if side < 0 else P.RIGHT_AT_END


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("distance", [0.5, 0.8, 1.5])
@pytest.mark.parametrize("slant", [0.0, 0.1])
def test_edge_beside_the_end(side, distance, slant):
    f = cut_film(side, distance, slant=slant)
    a = analysis(f)
    d = decide(a, ROLL, FrameSettings())
    assert (d.confidence, d.reasons) == (HIGH, ())
    assert lr_errors(d, f).max() < 0.05
    near, far = a.film if side < 0 else a.film[::-1]
    end = f.ends[0 if side < 0 else 1]
    assert near == pytest.approx(end - side * slant, abs=0.05)  # コマの高さの中で、最も内側
    assert np.isinf(far)


def test_log(caplog):
    a = analysis(cut_film(-1, 0.8))
    with caplog.at_level(logging.INFO, logger=P.__name__):
        decide(a, ROLL, FrameSettings())
    assert f"切り口=左{a.film[0]:.2f} 次点" in caplog.text


@pytest.mark.parametrize("side", SIDES)
def test_end_looks_like_a_perfect_edge(side):
    """塗りつぶさなければ、切り口が満点に近い縁になる(この対策が要る理由)"""
    f = cut_film(side, 0.5, density=0.03)
    c = coarse(ln_strip(f), *f.u)
    left, right = refine_lr(ln_strip(f), f.u[0], c.center, c.width)
    e = left if side < 0 else right
    assert e.score > 0.9 and abs(e.mid - f.ends[0 if side < 0 else 1]) < 0.2


def test_strip_without_an_end_is_not_touched():
    s = ln_strip(Film(light=LIGHT))
    covered, film = cover_film_ends(s, -29.0, (-29.0, 29.0))
    assert covered is s and film == WHOLE


def at_border(side, distance, lit):
    """切り口が写真の端のすぐ内側にあり、その外の透過光が lit だけ写っている"""
    f = cut_film(side, distance)
    end = f.ends[0 if side < 0 else 1]
    return replace(f, u=(end - lit, 29.0) if side < 0 else (-29.0, end + lit))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("lit", [0.075, 0.15, 0.275])
@pytest.mark.parametrize("distance", [0.2, 0.35, 0.5])
def test_short_light_at_the_border_of_the_photo(reference, side, lit, distance):
    """写真の端で切れた透過光は、短くても切り口の外。見落とすと、切り口をコマの縁と間違える"""
    f = at_border(side, distance, lit)
    a = analysis(f)
    near, far = a.film if side < 0 else a.film[::-1]
    assert near == pytest.approx(f.ends[0 if side < 0 else 1], abs=0.05) and np.isinf(far)
    d = decide(a, ROLL, FrameSettings())
    assert d.confidence is REVIEW or lr_errors(d, f).max() < 0.2
    strip, film = reference.film_ends(ln_strip(f), f.u[0], f.u)
    assert film == pytest.approx(a.film)
    np.testing.assert_allclose(strip, a.strip, atol=0.01)


@pytest.mark.parametrize("where", ["端から離れている", "端に接しているが、ごく短い"])
def test_short_light_is_not_an_end(where):
    f = Film(light=LIGHT)
    strip = ln_strip(f)
    n = strip.shape[1]
    strip[:, slice(n - 40, n - 30) if where == "端から離れている" else slice(n - 1, n)] = strip.max()
    covered, film = cover_film_ends(strip, f.u[0], f.u)
    assert film == WHOLE and covered is strip


def test_light_must_be_brighter_than_the_base():
    """透過光と未露光部を区別できない写真では、何もしない"""
    f = cut_film(1, 0.8)
    s = ln_strip(replace(f, light=0.05))
    assert cover_film_ends(s, f.u[0], f.u)[0] is s


def test_dark_area_beyond_the_light_box():
    """切り口の外で、ライトボックスも途切れている。その先も含めて塗りつぶす"""
    f = cut_film(1, 0.8, lit=2.0)
    a = analysis(f)
    d = decide(a, ROLL, FrameSettings())
    assert d.confidence is HIGH and lr_errors(d, f).max() < 0.05
    n = round((a.film[1] + 0.5 - f.u[0]) * C.STRIP_PPM)
    assert np.ptp(a.strip[400, n:]) == 0


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("distance", [-0.2, 0.0, 0.15])
def test_edge_overlapping_the_end_is_inferred(side, distance):
    """縁と切り口が重なると、縁は測れない。反対側とコマ長から決め、フィルムの外には出さない"""
    f = cut_film(side, distance)
    d = decide(analysis(f), ROLL, FrameSettings())
    assert (d.confidence, d.reasons) == (ESTIMATED, (at_end(side),))
    e = d.box.left if side < 0 else d.box.right
    assert e.source is EdgeSource.INFERRED
    end = f.ends[0 if side < 0 else 1]
    assert side * (e.mid - end) < 0.03
    assert abs(e.mid - (f.center + side * (f.width / 2 + min(distance, 0)))) < 0.05


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("distance, longer", [(0.0, 0.55), (0.1, 0.70)])
def test_hidden_edge_of_a_longer_frame(side, distance, longer):
    """ロールのコマ長から推定した位置は、切り口から離れている。そこに縁が見えないなら、縁は切り口に隠れている"""
    f = cut_film(side, distance)
    d = decide(analysis(f), replace(ROLL, width=f.width - longer), FrameSettings())
    assert lr_errors(d, f).max() > 0.3  # この試験が、推定の外れる条件を作れていること
    assert d.confidence is REVIEW and P.END_HIDDEN in d.reasons


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("distance", [-0.2, 0.0, 0.2])
@pytest.mark.parametrize("longer", [0.4, 0.55, 0.7])
def test_longer_frame_is_never_wrong_without_review(side, distance, longer):
    f = cut_film(side, distance)
    d = decide(analysis(f), replace(ROLL, width=f.width - longer), FrameSettings())
    goal = [f.center - f.width / 2, f.center + f.width / 2]
    goal[side > 0] += side * min(distance, 0)  # 切り口がコマの内側なら、切り口が正しい端
    error = np.abs([d.box.left.mid - goal[0], d.box.right.mid - goal[1]]).max()
    assert d.confidence is REVIEW or error < 0.25


@pytest.mark.parametrize("side", SIDES)
def test_inferred_from_an_edge_beside_the_end(side):
    """反対側の縁が見えず、切り口のある側の線から推定する。その線が像の中のもので、本当の縁は隠れているかもしれない"""
    edge = 1.0 + side * 36.9 / 2
    band = tuple(sorted((edge - side * 0.8, edge - side * 0.2)))  # 縁の内側にある、未露光と同じ明るさの帯
    far = {"left_step" if side > 0 else "right_step": 0.0}
    whole, cut = Film(light=LIGHT, clear=(band,), **far), cut_film(side, -0.1, clear=(band,), **far)
    d = decide(analysis(whole), ROLL, FrameSettings())
    assert d.confidence is ESTIMATED and lr_errors(d, whole).max() < 0.05  # 切り口がなければ、本当の縁から推定できる
    d = decide(analysis(cut), ROLL, FrameSettings())
    assert lr_errors(d, cut).min() > 0.3
    assert d.confidence is REVIEW and P.END_HIDDEN in d.reasons


@pytest.mark.parametrize("side", SIDES)
def test_frame_cut_in_the_middle(side):
    d = decide(analysis(cut_film(side, -1.0)), ROLL, FrameSettings())
    assert d.confidence is REVIEW and P.FILM_CUT in d.reasons


@pytest.mark.parametrize("side", SIDES)
def test_clear_edge_is_not_replaced(side):
    """コマ長がほかのコマと違うとき、はっきり見える縁を、外れた推定で置き換えない"""
    f = cut_film(side, 0.7)
    d = decide(analysis(f), replace(ROLL, width=f.width + 0.55), FrameSettings())
    assert d.confidence is REVIEW and d.reasons == (P.END_DISAGREE,)
    assert lr_errors(d, f).max() < 0.05


def test_both_ends_overlap():
    """1コマだけの切れ端。両側とも測れないので、互いから推定しない"""
    f = Film(light=LIGHT)
    f = replace(f, ends=(f.center - f.width / 2 - 0.05, f.center + f.width / 2 + 0.05))
    d = decide(analysis(f), ROLL, FrameSettings())
    assert d.confidence is REVIEW


def settle(side, near, far, ends, far_source=EdgeSource.MEASURED):
    """切り口に近い縁の規則だけを試す。near=(位置, 得点) は side 側の縁、ends は (その側, 反対側) の切り口。右側として書く"""
    a, b = (EdgeCurve(side * u, 0.0, 0.0, score, source)
            for (u, score), source in ((far, far_source), (near, EdgeSource.MEASURED)))
    limits = [side * x for x in ends]
    left, right, inferred, doubts = P._settle_film_end(*((a, b) if side > 0 else (b, a)), 36.9,
                                                       tuple(limits[::-1] if side > 0 else limits))
    return (right if side > 0 else left), inferred, doubts


@pytest.mark.parametrize("side", SIDES)
def test_weak_edge_near_the_end(side):
    """弱い縁は、推定とほぼ同じ位置なら測定値を残し、離れていれば推定に置き換える"""
    e, inferred, doubts = settle(side, (19.60, 0.2), (-17.2, 0.9), (20.0, -np.inf))  # 推定は 19.70
    assert (e.source, e.mid, inferred, doubts) == (EdgeSource.MEASURED, side * 19.60, [], [])
    e, inferred, doubts = settle(side, (19.60, 0.2), (-17.0, 0.9), (20.0, -np.inf))  # 推定は 19.90
    assert (e.source, inferred, doubts) == (EdgeSource.INFERRED, [at_end(side)], [])
    assert e.mid == pytest.approx(side * 19.90)


@pytest.mark.parametrize("side", SIDES)
def test_edge_is_not_inferred_from_one_at_the_other_end(side):
    """反対側の縁も切り口に近いときは、得点が高くても推定のもとにしない"""
    e, inferred, doubts = settle(side, (19.95, 0.1), (-17.0, 0.9), (20.0, -17.2))
    assert (e.source, e.mid, inferred) == (EdgeSource.MEASURED, side * 19.95, [])
    assert doubts == [P.END_DISAGREE]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("far, source, expected", [
    ((-17.2, 0.29), EdgeSource.MEASURED, []), ((-17.2, 0.9), EdgeSource.PLACEHOLDER, []),
    ((-17.2, 0.9), EdgeSource.INFERRED, [P.END_HIDDEN])])  # この側の縁から推定した値。この側に切り口があるので要確認
def test_only_a_clear_measured_edge_is_a_base(side, far, source, expected):
    """反対側の縁が弱いときや、測定値でないときは、推定のもとにしない"""
    assert settle(side, (19.95, 0.1), (-17.2, 0.30), (20.0, -np.inf))[1] == [at_end(side)]  # 確かな測定値なら、もとにする
    e, inferred, doubts = settle(side, (19.95, 0.1), far, (20.0, -np.inf), source)
    assert (e.source, e.mid, inferred, doubts) == (EdgeSource.MEASURED, side * 19.95, [], expected)


@pytest.mark.parametrize("side", SIDES)
def test_weak_edge_where_the_end_does_not_hide_it(side):
    """推定した位置が切り口から0.35mm以上離れているのに、縁がはっきり見えないときは要確認。弱い線は像の中のものかもしれない"""
    far = (-17.2, 0.9)  # 推定は 19.70
    for score, end, doubts in ((0.29, 20.06, [P.END_HIDDEN]), (0.0, 20.06, [P.END_HIDDEN]), (0.30, 20.06, []),
                               (0.29, np.inf, [])):  # 最後は、切り口が写っていない場合
        e, inferred, found = settle(side, (19.70, score), far, (end, -np.inf))
        assert (e.source, inferred, found) == (EdgeSource.MEASURED, [], doubts), (score, end)


@pytest.mark.parametrize("side", SIDES)
def test_inferred_edge_stays_in_the_covered_part(side):
    """見えない縁は、塗りつぶした所(切り口の内側0.2mm)か、その外にある"""
    for far, expected in ((-17.2, 19.80), (-17.0, 19.90), (-16.7, 20.0)):  # 推定は 19.70、19.90、20.20
        e, inferred, doubts = settle(side, (19.95, 0.0), (far, 0.9), (20.0, -np.inf))
        assert (inferred, doubts) == ([at_end(side)], [])
        assert e.mid == pytest.approx(side * expected)


@pytest.mark.parametrize("side", SIDES)
def test_base_with_its_own_end_needs_review(side):
    """1コマだけの切れ端。もとにした縁が切り口から離れていても、本物とは限らない"""
    e, inferred, doubts = settle(side, (19.95, 0.1), (-17.0, 0.9), (20.0, -18.0))
    assert (e.source, inferred, doubts) == (EdgeSource.INFERRED, [at_end(side)], [P.END_HIDDEN])


def test_light_beyond_the_end_does_not_change_the_tone(tmp_path):
    """切り口の外の透過光を使わないことが、写真から書き出しまで通っている(4.9)"""
    path = tmp_path / "a.png"
    s = synth.Scene(size=(2400, 1800), ends=(-np.inf, 1.0 + synth.FRAME_W / 2 + 0.6))
    Image.fromarray(synth.render(s)).convert("RGB").save(path)
    a = analyze(path)
    strip = make_display_strip(path, a)
    p = measure_tone(strip, a.box0)
    assert np.isfinite(strip.film[1])
    assert measure_tone(replace(strip, film=WHOLE), a.box0) != p  # 使えば変わる条件になっていること
    t = ToneSettings()
    full = render_full(load_linear(path)[1], a, a.box0, p, t, False)
    assert np.array_equal(render_export(path, a, a.box0, t, False), full)


@pytest.mark.parametrize("angle", [0, 90, 180])
def test_photo_with_an_end(tmp_path, angle):
    """写真から始めて、台形・傾きがあっても同じ結果になる"""
    s = synth.Scene(size=(2400, 1800) if angle != 90 else (1800, 2400), angle=angle + 2, tilt=(0.02, 0.01),
                    picture=(118.0, 3.0), ends=(-np.inf, 1.0 + synth.FRAME_W / 2 + 0.6))
    Image.fromarray(synth.render(s)).convert("RGB").save(tmp_path / "a.png")
    a = analyze(tmp_path / "a.png")
    assert a.error is None
    e = synth.true_edges(s, lambda q: P.px_to_film(a.map, q))
    assert abs(a.box0.left.mid - e["left"]) < 0.06 and abs(a.box0.right.mid - e["right"]) < 0.06
    assert np.isfinite(a.film).tolist() == ([True, False] if angle == 180 else [False, True])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("distance", [-0.8, -0.2, 0.1, 0.4, 0.8, 1.4])
def test_same_as_reference(reference, side, distance):
    """元の76枚には切り口が写っていないので、合成した帯で参照実装と比べる"""
    g = np.random.default_rng(int(10 * distance) + 100 * side + 200)
    # はっきりした縁 / ほかのコマより短い / 弱い縁 / 反対側の縁が見えない / ほかのコマより長い
    for near_step, longer, far_step in ((1, 0, 1), (1, 0.55, 1), (0.2, 0, 1), (1, 0, 0), (1, -0.55, 1)):
        steps = dict(zip(("left_step", "right_step")[::-side], (far_step, near_step)))
        f = cut_film(side, distance, slant=float(g.uniform(-0.3, 0.3)), center=float(g.uniform(-2, 2)),
                     density=float(g.choice([0.06, 0.12, 0.6])), **steps)
        s = ln_strip(f)
        strip, film = cover_film_ends(s, f.u[0], f.u)
        ref_strip, ref_film = reference.film_ends(s, f.u[0], f.u)
        assert np.array_equal(strip, ref_strip) and film == ref_film
        a = analysis(f)
        roll = replace(ROLL, phi=f.center % C.PITCH, width=f.width + longer)
        d = decide(a, roll, FrameSettings())
        r = reference.decide(a.strip.astype(np.float32), *f.u, dict(c=a.coarse_c),
                             dict(phi=roll.phi, W=roll.width, T=roll.top, B=roll.bottom, n=roll.n_frames,
                                  W_sd=roll.width_sd, phi_sd=roll.phase_sd, gap=roll.gap),
                             info=dict(vis=f.u, film=a.film, rms=0.01, shear=0.2))
        assert (d.confidence.name, " / ".join(d.reasons) or "四辺とも整合") == (r["conf"], r["why"].split("(0.")[0]), f
        for k, e in zip("LR", (d.box.left, d.box.right)):
            q = r["edges"][k]
            assert (e.pos, e.tilt, e.bow, e.score) == pytest.approx((q["pos"], q["tilt"], q["bow"], q["s"]), abs=1e-6)
