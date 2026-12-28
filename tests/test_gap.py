"""コマとコマの間を使った、弱い縁の決定と位置の確認(設計書4.6、4.7、5.6)。写真は使わない"""

from dataclasses import replace

import numpy as np
import pytest
from film import BASE, PPM, Film, analysis, film_map, ln_strip, solo, u_to_px
from test_decide import AUTO, ESTIMATED, HIGH, INFERRED, MEASURED, PLACEHOLDER, REVIEW, errors, roll, side_errors, sources
from test_film_end import cut_film
from test_roll import roll_of

from filmscan135.core.models import FrameSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging import pipeline as P
from filmscan135.imaging.gap import darkness, gap_widths, is_disputed, refine_pair, roll_gap
from filmscan135.imaging.pipeline import decide
from filmscan135.imaging.roll import compute_roll, turned_roll

THIN = Film(density=0.02, wave=0.6)  # 左右の縁の得点が、どちらも STRONG に届かない薄い像
ONE_SIDE = Film(left_step=0.0, wave=0.6)  # 左の縁だけが見えない
GAP = C.FRAME_PITCH - 36.9


def dark_at(f: Film, *centers, width=36.9):
    u, dark = darkness(ln_strip(f), *f.u, f.u, width)
    return [float(dark[np.abs(u - c).argmin()]) for c in centers]


# ---------------------------------------------------------------- 間の幅


@pytest.mark.parametrize("width", [35.6, 36.4, 36.9])
def test_gap_of_a_clear_frame(width):
    assert analysis(Film(width=width)).gaps == pytest.approx((C.FRAME_PITCH - width,) * 2, abs=0.06)


@pytest.mark.parametrize("film, n", [
    (Film(left_step=0.0), 0),  # 左の縁が弱い。右隣のコマの左の縁も弱いので、右側も測れない
    (Film(neighbors=False), 0),
    (Film(u=(-19.0, 29.0)), 1),  # 左隣のコマの縁は、写真の端に近すぎる
], ids=["弱い縁", "隣のコマがない", "写真の端"])
def test_gap_is_measured_between_two_clear_edges(film, n):
    assert len(analysis(film).gaps) == n


def test_gap_does_not_reach_beyond_the_film_end():
    """切り口の外に写ったものを、隣のコマとみなさない"""
    f = Film()
    strip = ln_strip(f)
    b = analysis(f).box0
    assert len(gap_widths(strip, f.u[0], (-29.0, 20.0), b.left, b.right)) == 1


def test_roll_gap():
    assert roll_gap([1.1, 1.2]) is None  # 標本が足りない
    assert roll_gap([1.1, 1.2, 1.1, 1.15, 3.0]) == pytest.approx(1.15)  # 1か所の誤りに引かれない
    assert roll_gap([1.0, 1.3, 1.6, 1.9]) is None  # コマ送りが不規則


def test_roll_values_have_the_spread_and_the_gap():
    items = [replace(a, gaps=(1.1, 1.2)) for a in roll_of(1.0)]
    r = compute_roll(items)
    assert r.gap == pytest.approx(1.15) and r.width_sd == C.SPREAD_MIN  # コマ長は全部同じ。下限になる
    assert r.phase_sd == pytest.approx(0.05, abs=0.03)
    widths = [36.6, 36.9, 37.2, 36.6, 36.9, 37.2]
    r = compute_roll([solo(f"{i}.png", 1.0 + 0.2 * (-1) ** i, width=w) for i, w in enumerate(widths)])
    assert r.gap is None
    assert (r.width_sd, r.phase_sd) == pytest.approx((np.sqrt(0.06), 0.2), abs=1e-6)
    back = turned_roll(r)  # 向きを変えても、ばらつきは同じ
    assert (back.width_sd, back.phase_sd) == (r.width_sd, r.phase_sd)


def test_spread_of_a_roll_with_turned_frames():
    """逆向きのコマは、向きをそろえてから比べる"""
    assert compute_roll(roll_of(1.0, turned=(0, 3))).phase_sd < 0.1


def test_gap_of_unusable_frames_is_ignored():
    good = [replace(a, gaps=(1.1,)) for a in roll_of(1.0, n=4)]
    bad = [replace(solo(f"x{i}.png", 1.0, score=0.2), gaps=(2.0, 2.0)) for i in range(4)]
    assert compute_roll(good + bad).gap == pytest.approx(1.1)


# ---------------------------------------------------------------- 間の暗さ


def test_only_the_gaps_are_clear():
    here, *others = dark_at(THIN, 1.0, 1.0 + C.PITCH, 1.0 - C.PITCH, 3.0, 13.0)
    assert here <= C.CLEAR_MAX / 3
    assert min(others) >= C.DARK_MIN


@pytest.mark.parametrize("bow", [-0.25, 0.25])
def test_bowed_gaps_are_clear(bow):
    f = THIN
    strip = ln_strip(f)
    t = np.linspace(-1.35, 1.35, len(strip))
    bent = np.stack([np.roll(row, round(x * 40)) for row, x in zip(strip, bow * (1 - np.clip(t, -1, 1) ** 2))])
    u, dark = darkness(bent, *f.u, f.u, f.width)
    assert dark[np.abs(u - f.center) < 0.3].min() <= C.CLEAR_MAX


@pytest.mark.parametrize("slope", [-0.01, 0.01])
def test_uneven_light_is_not_dark(slope):
    """照明のむらやかぶりの傾きは、両側の明るい方ではなく暗い方と比べるので、暗いとみなさない"""
    f = THIN
    u = np.linspace(0, 1, ln_strip(f).shape[1])
    v, dark = darkness((ln_strip(f) + 58 * slope * u).astype(np.float32), *f.u, f.u, f.width)
    assert dark[np.abs(v - f.center).argmin()] <= C.CLEAR_MAX


def test_flat_picture_looks_like_a_gap():
    """濃淡のない像の中は、付近のどこも同じ明るさなので、間と区別できない。位置を確かめたことにはならない"""
    assert dark_at(Film(density=0.02, u=(-45.0, 45.0)), 1.0 + 2 * C.PITCH)[0] <= C.CLEAR_MAX


def test_darkness_outside_the_photo():
    """片側しか写っていなければ、その側だけで調べる。どちらも写っていなければ、分からない"""
    f = replace(THIN, u=(-10.0, 29.0))
    assert dark_at(f, 1.0)[0] <= C.CLEAR_MAX
    f = replace(THIN, u=(-10.0, 12.0))
    assert np.isnan(dark_at(f, 1.0)[0])


# ---------------------------------------------------------------- 隣の縁との同時の当てはめ


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("shift", [-0.5, 0.0, 0.5])
@pytest.mark.parametrize("hidden", ["左右とも見える", "自分の縁が見えない", "隣の縁が見えない"])
def test_pair_of_edges(sign, shift, hidden):
    """このコマの縁か隣のコマの縁の、どちらか一方が見えれば位置が決まる"""
    # 左の間は「このコマの左の縁」と「隣のコマの右の縁」、右の間はその逆
    weak = {"左右とも見える": {}, "自分の縁が見えない": {"left_step" if sign < 0 else "right_step": 0.0},
            "隣の縁が見えない": {"right_step" if sign < 0 else "left_step": 0.0}}[hidden]
    f = Film(**weak)
    true = f.center + sign * f.width / 2
    score, e = refine_pair(ln_strip(f), f.u[0], true + shift, GAP, sign)
    assert score > (1.5 if not weak else 0.7)
    assert e.source is INFERRED
    assert abs(e.mid - true) <= (0.06 if hidden != "自分の縁が見えない" else C.PAIR_GAP_TOL + 0.06)


def test_pair_of_edges_allows_a_small_difference_of_the_gap():
    f = Film()
    true = f.center + f.width / 2
    for gap in (GAP - 0.15, GAP + 0.15):
        score, e = refine_pair(ln_strip(f), f.u[0], true + 0.2, gap, 1)
        assert score > 1.4 and abs(e.mid - true) < 0.11


def ends_early(f: Film, side: int, by: float) -> Film:
    """コマの端の by mm だけ、像の濃さがない。本当の縁の内側に、このコマ自身の線ができる"""
    x = f.center + side * f.width / 2
    return replace(f, clear=((min(x, x - side * by), max(x, x - side * by)),))


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("by, disputed", [(0.0, False), (0.2, False), (0.5, True)])
def test_own_line_away_from_the_neighbor(side, by, disputed):
    """隣のコマの縁から決めた位置から離れた所に、このコマ自身の線がある"""
    f = ends_early(THIN, side, by)
    at = f.center + side * f.width / 2
    assert is_disputed(ln_strip(f), f.u[0], at, side, edge(at)) is disputed
    assert not is_disputed(ln_strip(replace(f, density=0.002)), f.u[0], at, side, edge(at))  # 弱い線は手がかりにならない


# ---------------------------------------------------------------- 片側の推定


def edge(pos, bow=0.0):
    return replace(solo("a", 1.0).box0.right, pos=pos - bow, bow=bow)


def test_inference_weighs_the_width_and_the_phase():
    """コマ長0.4mm分だけ違うときの推定。ばらつきの小さい方に寄る"""
    right = edge(1.0 + 37.3 / 2, bow=0.1)  # 位相の中心で折り返すと、コマ長は 37.3 になる
    left = edge(0.0)
    for sd, width in (((0.05, 0.5), 36.9), ((0.5, 0.05), 37.3), ((0.2, 0.1), 37.1)):
        r = roll(width_sd=sd[0], phase_sd=sd[1])
        e, clash = P._infer(left, right, -1, r, [r])
        assert right.mid - e.mid == pytest.approx(width, abs=0.02)
        assert (e.bow, e.tilt, e.source, clash) == (-0.1, 0.0, INFERRED, False)


def test_inference_without_the_phase():
    r = roll(phi=None, width_sd=0.5)
    e, clash = P._infer(edge(0.0), edge(20.0), -1, r, [r])
    assert e.mid == pytest.approx(20.0 - 36.9) and not clash


@pytest.mark.parametrize("n, conf, reasons", [(2, REVIEW, (P.LEFT_INFERRED, P.NO_WIDTH)), (3, ESTIMATED, (P.LEFT_INFERRED,))])
@pytest.mark.parametrize("manual", [False, True])
def test_inference_needs_a_measured_width(n, conf, reasons, manual):
    """基準のコマが足りなければ、コマ長は既定値。手で位置を決めても、コマ長が正しいとは限らない"""
    s = FrameSettings(center_px=u_to_px(film_map(), 1.0)) if manual else AUTO
    d = decide(analysis(ONE_SIDE), roll(phi=None, n_frames=n), s)
    assert (d.confidence, d.reasons) == (conf, reasons)


def test_two_inferences_clash():
    """コマ長と位相のどちらかが誤っている。コマ長だけで置き、要確認にする"""
    d = decide(analysis(ONE_SIDE), roll(width=36.1), AUTO)
    assert (d.confidence, d.reasons) == (REVIEW, (P.LEFT_INFERRED, P.INFER_CONFLICT))
    assert d.box.width == pytest.approx(36.1)


def test_clash_is_not_asked_at_a_manual_center():
    """手で位置を決めたコマは、ロールの位相と違っていてよい"""
    a = analysis(ONE_SIDE)
    d = decide(a, roll(width=36.1), FrameSettings(center_px=u_to_px(film_map(), 1.0)))
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.LEFT_INFERRED,))
    assert d.box.width == pytest.approx(36.1)


def test_neighbor_settles_the_clash():
    """隣のコマの縁が見えれば、食い違いの正しい方が分かる"""
    d = decide(analysis(ONE_SIDE), roll(width=36.1, gap=GAP), AUTO)
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.LEFT_INFERRED,))
    assert errors(d, ONE_SIDE)[:2].max() < C.PAIR_GAP_TOL + 0.06


@pytest.mark.parametrize("side", ["left", "right"])
def test_inferred_edge_follows_the_neighbor(side):
    """反りでコマ長がほかのコマと0.5mm違う。隣のコマの縁から決めた方が正しい"""
    f = Film(width=36.4, wave=0.6, **{f"{side}_step": 0.0})
    a = analysis(f)
    far, near = (decide(a, roll(gap=g), AUTO) for g in (None, C.FRAME_PITCH - f.width))
    assert far.confidence is near.confidence is ESTIMATED
    assert getattr(near.box, side).source is INFERRED
    assert errors(near, f)[:2].max() < 0.18 < errors(far, f)[:2].max()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("by", [0.5, -0.5])
def test_only_this_gap_is_different(reference, side, by):
    """このコマだけ間の幅が違うと、隣のコマから決めた縁は同じだけずれる。コマ長とも位相とも合わないので使わない"""
    f = Film(wave=0.6, **{f"{side}_step": 0.0})
    a, r = analysis(f), roll(gap=GAP + by)
    reason = P.LEFT_INFERRED if side == "left" else P.RIGHT_INFERRED
    d = decide(a, r, AUTO)
    assert (d.confidence, d.reasons) == (REVIEW, (reason, P.NEIGHBOR_CONFLICT))
    assert errors(d, f)[:2].max() < 0.05
    same_as_reference(reference, a, r, d)
    d = decide(a, r, FrameSettings(center_px=u_to_px(film_map(), f.center)))  # 手で位置を決めたコマでは問わない
    assert (d.confidence, d.reasons) == (ESTIMATED, (reason,))
    same_as_reference(reference, a, r, d, near=f.center)


def own_line(inside: float) -> tuple[Film, np.ndarray]:
    """左の縁が見えず、隣のコマもない。本当の縁の inside mm だけ内側に、像の中の弱い線がある"""
    f = replace(ONE_SIDE, neighbors=False)
    strip = ln_strip(f)
    u = f.u[0] + (np.arange(strip.shape[1]) + 0.5) / PPM
    x = f.center - f.width / 2 + inside
    strip[:, (u > x - 0.35) & (u <= x)] += 0.03
    return f, strip


@pytest.mark.parametrize("inside", [0.9, 1.0])
@pytest.mark.parametrize("shift, conf, reasons", [
    (0.0, ESTIMATED, (P.LEFT_INFERRED,)), (0.31, REVIEW, (P.LEFT_INFERRED, P.INFER_CONFLICT))])
def test_own_weak_line_is_not_a_neighbor(reference, inside, shift, conf, reasons):
    """コマ長が合わないので捨てた弱い線を、隣のコマの縁が見えないのに「隣から決めた縁」として拾い直さない。

    位相が shift だけ違うと、位相から推定した縁は2倍ずれ、そこから探すと弱い線に届く
    """
    f, strip = own_line(inside)
    a, r = analysis(f, strip=strip), roll(phi=f.center + shift, gap=GAP)
    left, line = f.center - f.width / 2, a.box0.left
    assert C.WEAK <= line.score < C.STRONG and abs(line.mid - left - inside) < 0.1  # 弱い線を見つけている
    score, e = refine_pair(strip, f.u[0], left + 2 * shift, GAP, -1)
    assert (score >= C.PAIR_MIN) == (shift > 0) and score - e.score < C.WEAK  # 届けば、このコマの線だけで和が足りる
    d = decide(a, r, AUTO)
    assert (d.confidence, d.reasons) == (conf, reasons)
    assert side_errors(d, f) < 0.1
    same_as_reference(reference, a, r, d)


def test_own_weak_line_against_the_inference(reference):
    """本当の縁が弱く、ロール値が狂っていて、推定した縁が0.6mm外れている。隣のコマの縁は見えない。

    弱い線の方が正しいとも限らないので、その位置は使わないが、食い違いは要確認にする
    """
    f = Film(left_step=0.3, wave=0.6, neighbors=False)
    a, r = analysis(f), roll(phi=f.center + 0.3, width=36.0, width_sd=0.4, gap=GAP)
    assert C.PAIR_MIN < a.box0.left.score < C.STRONG
    d = decide(a, r, AUTO)
    assert (d.confidence, d.reasons) == (REVIEW, (P.LEFT_INFERRED, P.OWN_LINE))
    assert d.box.left.source is INFERRED and errors(d, f)[0] > 0.5
    same_as_reference(reference, a, r, d)
    d = decide(a, r, FrameSettings(center_px=u_to_px(film_map(), f.center)))  # 手で位置を決めたコマでは問わない
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.LEFT_INFERRED,))


def test_inferred_edge_with_an_own_line(monkeypatch):
    """隣のコマから決めた縁と違う所に、このコマ自身の線がある。手で位置を決めたコマでは問わない"""
    a, r = analysis(ONE_SIDE), roll(gap=GAP)
    assert decide(a, r, AUTO).reasons == (P.LEFT_INFERRED,)
    monkeypatch.setattr(P, "is_disputed", lambda *_: True)
    d = decide(a, r, AUTO)
    assert (d.confidence, d.reasons) == (REVIEW, (P.LEFT_INFERRED, P.OWN_LINE))
    d = decide(a, r, FrameSettings(center_px=u_to_px(film_map(), 1.0)))
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.LEFT_INFERRED,))


# ---------------------------------------------------------------- 左右とも弱いコマ


@pytest.mark.parametrize("gap", [None, GAP])
@pytest.mark.parametrize("center", [-3.0, 0.3, 1.0, 2.2])
def test_thin_picture(center, gap):
    f = replace(THIN, center=center)
    a = analysis(f)
    assert max(a.box0.left.score, a.box0.right.score) < C.STRONG  # この試験が、薄い像を作れていること
    d = decide(a, roll(phi=center % C.PITCH, gap=gap), AUTO)
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.WEAK_BUT_CLEAR,))
    assert side_errors(d, f) < 0.15
    assert PLACEHOLDER not in sources(d)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("by, conf", [(0.2, ESTIMATED), (0.5, REVIEW)])
def test_thin_picture_with_an_own_line(reference, side, by, conf):
    """隣のコマの縁と、このコマ自身の線が別の位置を指す。どちらが正しいか分からないので、要確認にする"""
    f = ends_early(THIN, side, by)
    a, r = analysis(f), roll(gap=GAP)
    u = f.u[0] + (np.arange(a.strip.shape[1]) + 0.5) / 40
    neighbor = np.abs(u - f.center) > f.width / 2 + GAP / 2  # 隣のコマは濃い
    a = replace(a, strip=np.where(neighbor, ln_strip(Film()), a.strip).astype(np.float16))
    assert decide(a, r, AUTO).confidence is conf
    q = reference.decide(a.strip.astype(np.float32), *f.u, dict(c=a.coarse_c), for_reference(r),
                         info=dict(vis=f.u, film=a.film, film_mid=a.film_mid, rms=0.01, shear=0.2))
    assert q["conf"] == conf.name


@pytest.mark.parametrize("side, by", [(-1, 0.5), (1, 0.7)])
@pytest.mark.parametrize("neighbors, gap", [(True, None), (True, GAP), (False, GAP)],
                         ids=["間の幅が不規則", "隣のコマも薄い", "隣のコマがない"])
def test_thin_picture_with_one_wrong_edge(reference, side, by, neighbors, gap):
    """像の端が本当の縁の内側にある(画面の端が黒い)。隣のコマからは分からないので、コマ長で気づく"""
    f = ends_early(replace(THIN, neighbors=neighbors), side, by)
    a, r = analysis(f), roll(gap=gap)
    assert max(a.box0.left.score, a.box0.right.score) < C.STRONG
    d = decide(a, r, AUTO)
    assert d.confidence is REVIEW and P.WEAK_EDGES in d.reasons
    same_as_reference(reference, a, r, d)


def test_unexposed_frame_needs_review():
    """ほとんど何も写っていなければ、どこも素抜けに見えるので決められない"""
    d = decide(analysis(replace(THIN, density=0.004)), roll(gap=GAP), AUTO)
    assert d.confidence is REVIEW and P.WEAK_EDGES in d.reasons


@pytest.mark.parametrize("values", [dict(phi=2.2), dict(phi=3.3), dict(phi=0.0), dict(phi=2.2, gap=GAP), dict(phi=None),
                                    dict(width=35.6), dict(width=38.2)])
def test_thin_picture_with_wrong_roll_values(values):
    """ロール値が誤っていれば、薄い像の位置を信じない"""
    d = decide(analysis(THIN), roll(**values), AUTO)
    assert d.confidence is REVIEW


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("distance, confirmed", [(-0.5, False), (0.0, False), (0.2, False), (0.8, False), (2.0, True)])
def test_thin_picture_at_the_film_end(side, distance, confirmed):
    """切り口のある側では、縁が隠れて、内側の別の線を拾っているかもしれない。隣のコマの縁まで見えていれば信じる"""
    f = replace(cut_film(side, distance), density=0.02, wave=0.6)
    a = analysis(f)
    assert np.isfinite(a.film[side > 0])
    phi = f.center % C.PITCH
    assert decide(a, roll(phi=phi), AUTO).confidence is REVIEW
    d = decide(a, roll(phi=phi, gap=GAP), AUTO)
    assert (d.confidence is ESTIMATED) == confirmed and (not confirmed or side_errors(d, f) < 0.15)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("distance", [0.5, 0.8])
def test_own_line_at_the_film_end(reference, side, distance):
    """切り口のある側で、隣のコマの縁が見えない。このコマの中の線だけで決まった位置は、信じない"""
    f = ends_early(replace(cut_film(side, distance), density=0.03, wave=0.6), side, 0.35)  # コマ長では気づかない
    a, r = analysis(f), roll(gap=GAP)
    e = a.box0.left if side < 0 else a.box0.right
    assert C.PAIR_MIN < e.score < C.STRONG and np.isfinite(a.film[side > 0])
    d = decide(a, r, AUTO)
    assert d.confidence is REVIEW and P.WEAK_EDGES in d.reasons
    same_as_reference(reference, a, r, d)


# ---------------------------------------------------------------- 位置の疑い


def test_solo_disagreement_is_settled_by_the_gaps():
    """片側を推定したコマで、単独判定だけが別の所を見つけた"""
    a = analysis(ONE_SIDE)
    d = decide(replace(a, coarse_c=a.coarse_c + 5), roll(), AUTO)
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.LEFT_INFERRED,))
    assert errors(d, ONE_SIDE).max() < 0.05


def doubts_of(f: Film, center: float, r, longer: float = 0.0, doubts=(P.SMALL_MARGIN, P.DISAGREE)) -> list[str]:
    """longer: 右の縁だけを外へずらす量"""
    a = analysis(f)
    left, right = (solo("a", center).box0.left, edge(center + f.width / 2 + longer))
    return P._Gap(a.strip.astype(np.float32), a, r, [r]).settle_doubts(left, right, list(doubts))


def test_doubts_are_settled_only_where_the_gaps_are_clear():
    assert doubts_of(THIN, 1.0, roll()) == []
    # 位相もろとも誤った位置では、間が素抜けにならない
    for wrong in (1.0 + C.PITCH, 3.0):
        assert doubts_of(THIN, wrong, roll(phi=wrong % C.PITCH)) == [P.SMALL_MARGIN, P.DISAGREE]
    # 像が一様で、ほかの位置も素抜けに見えるなら、確かめたことにならない
    assert doubts_of(replace(THIN, wave=0.0), 1.0, roll()) == [P.SMALL_MARGIN, P.DISAGREE]


def test_disagreement_stays_when_one_edge_is_wrong():
    """片側の縁だけが外れていると、中心のずれは半分なので、間も中心も合って見える。コマ長で気づく"""
    assert doubts_of(THIN, 1.0, roll(), longer=0.35) == []
    assert doubts_of(THIN, 1.0, roll(), longer=0.45) == [P.DISAGREE]


@pytest.mark.parametrize("longer, left", [(-0.45, [P.SMALL_MARGIN]), (-0.35, []), (0.35, []), (0.45, [P.SMALL_MARGIN])])
def test_small_margin_stays_when_one_edge_is_wrong(longer, left):
    """単独判定と食い違っていなくても、コマ長を確かめる"""
    assert doubts_of(THIN, 1.0, roll(), longer=longer, doubts=[P.SMALL_MARGIN]) == left


@pytest.mark.parametrize("by, left_gap, right_gap, density", [
    (0.0, 0.4, 2.0, 0.25), (0.5, 0.4, 2.5, 0.25), (0.7, 0.3, 1.6, 0.06), (1.0, 0.4, 2.0, 0.25)])
def test_wrong_edge_with_a_small_margin(reference, by, left_gap, right_gap, density):
    """右の縁が、はっきりした線(黒い被写体の端)へ by mm だけ内側にずれ、隣の位置にも似た素抜けがある"""
    true = Film()
    lo, hi = true.center - true.width / 2, true.center + true.width / 2
    f = Film(center=true.center + C.PITCH / 2, width=true.width + C.PITCH, neighbors=False, wave=0.6, density=density,
             clear=((lo + C.PITCH - left_gap, lo + C.PITCH), (hi - by, hi + right_gap)))
    a, r = analysis(f), roll()
    assert P.coarse(a.strip.astype(np.float32), *f.u, [r.phi]).margin < C.MARGIN_MIN
    d = decide(a, r, AUTO)
    assert (d.confidence, d.reasons) == ((REVIEW, (P.SMALL_MARGIN,)) if by else (HIGH, ()))
    assert errors(d, true)[:2] == pytest.approx([0, by], abs=0.06)  # 枠は、内側の線のまま
    same_as_reference(reference, a, r, d)


def test_disagreement_stays_when_the_second_search_disagrees(monkeypatch):
    """間が素抜けでも、位相を使わない探し直しが別の所を選べば、単独判定との食い違いは残す"""
    real = P.coarse
    monkeypatch.setattr(P, "coarse", lambda *a, **kw: replace(c := real(*a, **kw), center=c.center + C.AGREE + 0.3))
    assert doubts_of(THIN, 1.0, roll()) == [P.DISAGREE]


def test_flat_strip_does_not_crash():
    """何も写っていない帯"""
    f = Film()
    strip = np.full(ln_strip(f).shape, BASE, np.float32)
    a = replace(analysis(f), strip=strip.astype(np.float16))
    assert decide(a, roll(gap=GAP), AUTO).confidence is REVIEW


# ---------------------------------------------------------------- 参照実装との比較


def for_reference(r):
    return dict(phi=r.phi, W=r.width, T=r.top, B=r.bottom, W_sd=r.width_sd, phi_sd=r.phase_sd, gap=r.gap,
                n=r.n_frames)


def same_as_reference(reference, a, r, d, near=None):
    """判定、理由、左右の縁が、参照実装と同じ"""
    q = reference.decide(a.strip.astype(np.float32), a.u0, a.u1, dict(c=a.coarse_c), for_reference(r), near=near,
                         info=dict(vis=a.visible, film=a.film, film_mid=a.film_mid, rms=0.01, shear=0.2))
    assert (d.confidence.name, " / ".join(d.reasons) or "四辺とも整合") == (
        q["conf"], " / ".join(w.split("(0.")[0] for w in q["why"].split(" / "))), r
    for k, e in zip("LR", (d.box.left, d.box.right)):
        v = q["edges"][k]
        assert (e.pos, e.tilt, e.bow, e.score) == pytest.approx((v["pos"], v["tilt"], v["bow"], v["s"]), abs=1e-5), r
        assert {"測定": MEASURED, "推定": INFERRED, "仮置き": PLACEHOLDER}[q["src"][k]] is e.source, r


@pytest.mark.parametrize("seed", range(30))
def test_same_as_reference(reference, seed):
    """薄い像、片側だけ弱い縁、狂ったロール値を、いろいろに組み合わせる"""
    g = np.random.default_rng(seed)
    for _ in range(4):
        f = Film(center=float(g.uniform(-3, 3)), width=float(g.choice([35.6, 36.5, 36.9])), wave=float(g.choice([0, 0.3, 0.6])),
                 density=float(g.choice([0.01, 0.02, 0.03, 0.12])), left_step=float(g.choice([0, 0.2, 1])),
                 right_step=float(g.choice([0, 1, 1])), neighbors=bool(g.random() < 0.8),
                 u=(float(g.choice([-29, -19])), 29.0))
        r = roll(phi=float((f.center + g.choice([0, 0, 0, 0.3, 1.0])) % C.PITCH), width=f.width + float(g.choice([0, 0, 0.4, -0.9])),
                 width_sd=float(g.choice([0.05, 0.4])), phase_sd=float(g.choice([0.05, 0.3])),
                 gap=None if g.random() < 0.3 else C.FRAME_PITCH - f.width)
        if seed >= 24:  # 基準のコマが足りないロール
            r = roll(phi=None, n_frames=2)
        a = analysis(f)
        a = replace(a, coarse_c=a.coarse_c + float(g.choice([0, 0, 4.75])))
        strip = a.strip.astype(np.float32)
        near = f.center + 0.2 if g.random() < 0.2 else None
        d = decide(a, r, FrameSettings(center_px=near and u_to_px(a.map, near)))
        same_as_reference(reference, a, r, d, near)
        widths = reference.gap_widths(strip, f.u[0], f.u, q0 := reference.refine_lr(strip, f.u[0], dict(c=f.center, W=f.width)))
        left, right = (replace(d.box.left, pos=q0[k]["pos"], bow=q0[k]["bow"], score=q0[k]["s"]) for k in "LR")
        assert gap_widths(strip, f.u[0], f.u, left, right) == pytest.approx(tuple(widths), abs=1e-6)


# ---------------------------------------------------------------- 境目の条件


def test_neighbor_needs_to_match_only_one_of_the_two_guesses(reference):
    """コマ長の推定に合えば、位相の推定と0.4mmより離れていても、隣のコマから決めた縁を使う"""
    f = ONE_SIDE
    a, r = analysis(f), roll(phi=(f.center - 0.25) % C.PITCH, gap=GAP)
    d = decide(a, r, AUTO)
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.LEFT_INFERRED,))
    assert errors(d, f)[:2].max() < 0.2
    same_as_reference(reference, a, r, d)


@pytest.mark.parametrize("shift", [-0.45, -0.6])
def test_clash_with_a_far_neighbor_is_placed_by_the_width(reference, shift):
    """2通りの推定が食い違い、隣から決めた位置がどちらにも合わないときは、コマ長だけで決めて要確認にする"""
    f = ONE_SIDE
    a, r = analysis(f), roll(phi=(f.center + shift) % C.PITCH, gap=GAP + 0.5)
    d = decide(a, r, AUTO)
    assert d.confidence is REVIEW and P.INFER_CONFLICT in d.reasons and P.NEIGHBOR_CONFLICT not in d.reasons
    assert errors(d, f)[:2].max() < 0.05
    same_as_reference(reference, a, r, d)


@pytest.mark.parametrize("by, low, high", [(-0.3, -0.25, -0.1), (0.3, 0.15, 0.35)])
def test_neighbor_within_the_tolerance_is_used(reference, by, low, high):
    """間の幅の違いが0.4mmまでなら、隣のコマから決めた縁を使う"""
    f = ONE_SIDE
    a, r = analysis(f), roll(gap=GAP + by)
    d = decide(a, r, AUTO)
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.LEFT_INFERRED,))
    assert low < d.box.left.mid - (f.center - f.width / 2) < high  # コマ長だけで決めた位置(ずれ約0)ではない
    same_as_reference(reference, a, r, d)


@pytest.mark.parametrize("hidden, side", [("left", 1), ("right", -1)])
def test_clash_beside_a_doubtful_end(reference, hidden, side):
    """推定が食い違い、切り口の疑いもあるコマ。切り口から推定していなければ、コマ長だけで決める"""
    f = cut_film(side, 1.5, wave=0.6, **{f"{hidden}_step": 0.0})
    a, r = analysis(f), roll(phi=(f.center + 0.45) % C.PITCH)
    d = decide(a, r, AUTO)
    assert d.confidence is REVIEW and {P.END_HIDDEN, P.INFER_CONFLICT} <= set(d.reasons)
    same_as_reference(reference, a, r, d)


def test_difference_of_exactly_the_tolerance(reference):
    """隣から決めた縁と推定の差が、ちょうど0.30mmになる帯。丸めの違いで、本体と参照実装が分かれない"""
    f = Film(center=2.894231566750225, density=0.03, wave=0.6, left_step=0.5)
    a, r = analysis(f), roll(phi=2.894231566750225, phase_sd=0.05, gap=0.7000000000000014)
    same_as_reference(reference, a, r, decide(a, r, AUTO))


@pytest.mark.parametrize("over, conflict", [(1e-12, False), (1e-6, True)])
def test_rounding_at_the_tolerance(monkeypatch, over, conflict):
    """丸めの分だけ0.30mmを超えた差は、超えていないとみなす(TIE)。本体の2か所を直に確かめる"""
    f = ONE_SIDE
    a, r = analysis(f), roll(gap=GAP)
    strip = a.strip.astype(np.float32)
    at = f.center + f.width / 2
    far = replace(a.box0.right, pos=at + 5.0, tilt=0.0, bow=0.0)
    seen = []
    with monkeypatch.context() as m:
        m.setattr("filmscan135.imaging.gap._refine", lambda *x: seen.append(replace(far, pos=at, score=1.0)) or seen[-1])
        assert is_disputed(strip, a.u0, at, 1, replace(far, pos=at + C.PAIR_OWN_TOL + over)) is conflict
    assert seen

    guess = replace(a.box0.left, pos=0.0, tilt=0.0, bow=0.0, source=INFERRED)
    found = replace(guess, pos=C.PAIR_OWN_TOL + over)
    gap = P._Gap(strip, a, r, [r])
    monkeypatch.setattr(gap, "_beside_neighbor", lambda *x: (found, False, False))
    assert gap.measure_inferred(guess, a.box0.right, False)[3] == (P.OWN_LINE if conflict else None)


@pytest.mark.parametrize("film, values", [
    # 両側を弱い縁で決めると、コマ長の推定と位相の推定が食い違う
    (Film(center=-1.1351819427955785, width=35.9, density=0.014, wave=0.6, clear=((-19.08518194279558, -18.785181942795578),)),
     dict(phi=4.014818057204422, phase_sd=0.3, gap=2.5000000000000013)),
    # 中心が位相に合わない
    (Film(center=-0.2905041003803146, width=37.4, density=0.022, wave=0.6, clear=((17.809495899619684, 18.409495899619685),)),
     dict(phi=0.3094958996196854, width_sd=0.4, phase_sd=0.05, gap=0.6000000000000014)),
    # 素抜けで探し直すと、次点との差が小さい
    (Film(center=2.7026449309298766, width=36.4, density=0.03, wave=0.3, neighbors=False,
          clear=((20.302644930929873, 20.902644930929874),)),
     dict(phi=3.3026449309298767, width=37.199999999999996, phase_sd=0.3)),
])
def test_thin_frames_that_must_stay_in_review(reference, film, values):
    """規則を1つ外すと、確認なしで0.4mm以上誤る帯(薄い像の点検の指摘5)"""
    a, r = analysis(film), roll(**values)
    d = decide(a, r, AUTO)
    assert d.confidence is REVIEW
    same_as_reference(reference, a, r, d)
