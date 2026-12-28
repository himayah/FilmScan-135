"""最終決定と確信度の規則、手動の位置、候補(設計書4.4〜4.7)。写真は使わず、帯から始める"""

import logging
from dataclasses import replace

import numpy as np
import pytest
from film import BASE, GOOD_LATTICE, PPM, Film, analysis, failed, film_map, ln_strip, solo, u_to_px

from filmscan135.core.models import Confidence, EdgeSource, FrameSettings, RollValues
from filmscan135.imaging import constants as C
from filmscan135.imaging import pipeline as P
from filmscan135.imaging.frame_finder import _vote, coarse, refine_lr, refine_tb
from filmscan135.imaging.pipeline import candidates, decide
from filmscan135.imaging.strip import V0

HIGH, ESTIMATED, REVIEW = Confidence.HIGH, Confidence.ESTIMATED, Confidence.REVIEW
MEASURED, INFERRED = EdgeSource.MEASURED, EdgeSource.INFERRED
ROLL, PLACEHOLDER = EdgeSource.ROLL, EdgeSource.PLACEHOLDER
AUTO = FrameSettings()


def roll(phi=1.0, turned=(), **kw):
    return RollValues(**{**dict(phi=phi, width=36.9, top=1.60, bottom=26.45, n_frames=8, turned=turned), **kw})


def errors(d, f: Film):
    b = d.box
    return np.abs([b.left.mid - (f.center - f.width / 2), b.right.mid - (f.center + f.width / 2),
                   b.top.mean - f.top, b.bottom.mean - f.bottom])


def side_errors(d, f: Film) -> float:
    """左右の辺の誤差の最大。中央だけでなく、上端と下端でも比べる(中央だけ合って、四隅が歪むことがある)"""
    t = np.array([-1.0, 0.0, 1.0])
    return max(np.abs(e.at(t) - (f.center + sign * f.width / 2)).max() for e, sign in ((d.box.left, -1), (d.box.right, 1)))


def sources(d):
    return tuple(getattr(d.box, k).source for k in ("left", "right", "top", "bottom"))


@pytest.fixture(scope="module")
def plain():
    f = Film()
    return f, analysis(f)


def test_clear_frame(plain):
    f, a = plain
    before = a.strip.copy()
    d = decide(a, roll(), AUTO)
    assert (d.confidence, d.reasons, d.turned) == (HIGH, (), False)
    assert errors(d, f).max() < 0.03
    assert sources(d) == (MEASURED,) * 4
    assert np.array_equal(a.strip, before)


@pytest.mark.parametrize("density", [0.12, 0.2, 0.5, 1.0])
def test_dense_picture_is_not_biased(density):
    """像が濃いと、縁の得点は前後約0.1mmで頭打ちの同点になる。それでも左や上へ寄らないこと"""
    e = []
    for c in np.arange(1.0, 1.05, 0.0125):
        b = analysis(Film(center=float(c), density=density)).box0
        e.append([b.left.mid - (c - 18.45), b.right.mid - (c + 18.45), b.top.mean - 1.60, b.bottom.mean - 26.45])
        assert max(abs(b.left.bow), abs(b.right.bow)) < 0.06  # まっすぐな縁を、弓なりと取り違えない
    assert np.abs(e).max() < 0.03
    assert np.abs(np.mean(e, 0)).max() < 0.02


def test_tie_between_two_lines_picks_one():
    """縁の0.2mm内側にもう1本の線があり、どちらも満点。間の何もない所ではなく、段差の大きい縁を選ぶ"""
    f = Film(density=0.3)
    s = ln_strip(f)
    edge = f.center - f.width / 2
    u = f.u[0] + (np.arange(s.shape[1]) + 0.5) / PPM
    s[:, (u > edge + 0.2) & (u < edge + 0.4)] = BASE - 0.05
    left, _ = refine_lr(s, f.u[0], f.center, f.width)
    assert abs(left.mid - edge) < 0.03


@pytest.mark.parametrize("side", ["left", "right"])
def test_one_weak_edge_is_inferred(side):
    f = Film(**{f"{side}_step": 0.0})
    d = decide(analysis(f), roll(), AUTO)
    assert d.confidence is ESTIMATED
    assert d.reasons == ((P.LEFT_INFERRED if side == "left" else P.RIGHT_INFERRED),)
    assert getattr(d.box, side).source is INFERRED
    assert d.box.width == pytest.approx(36.9, abs=0.03)
    assert errors(d, f).max() < 0.05


def test_two_weak_edges_need_review():
    d = decide(analysis(Film(left_step=0, right_step=0)), roll(), AUTO)
    assert d.confidence is REVIEW and P.WEAK_EDGES in d.reasons
    assert sources(d)[:2] == (PLACEHOLDER, PLACEHOLDER)
    assert d.box.width == pytest.approx(36.9)


def test_wrong_width_of_weak_side_is_replaced():
    """コマ長が0.8mm超違うとき、弱い方の縁を捨てる。得点0.3以上の縁は捨てない"""
    left = replace(solo("a", 1.0).box0.left, score=0.2)
    right = solo("a", 1.0).box0.right
    for shift, source in ((0.7, MEASURED), (0.9, INFERRED)):
        l, r, conf, *_ = P._settle_lr(replace(left, pos=left.pos + shift), right, 1.0, roll(), [roll()])
        assert l.source is source and r is right
        assert conf is (HIGH if source is MEASURED else ESTIMATED)
    strong = replace(left, pos=left.pos + 0.9, score=0.35)
    assert P._settle_lr(strong, right, 1.0, roll(), [roll()])[0] is strong


def test_inferred_edge_is_symmetric_and_mirrors_bow():
    b = solo("a", 1.0).box0
    left, right = replace(b.left, score=0.05), replace(b.right, bow=-0.2, tilt=0.1)
    r = roll(phi=(right.mid - 36.9 / 2) % C.PITCH)
    l, *_ = P._settle_lr(left, right, 1.0, r, [r])
    assert l.mid == pytest.approx(right.mid - 36.9)
    assert (l.bow, l.tilt, l.score) == (0.2, 0.0, 0.05)


def test_two_equal_positions_need_review():
    """4.75mm離れた2つの位置が同じくらい合うときは、決められないとする"""
    left, right = 1.0 - 36.9 / 2, 1.0 + 36.9 / 2
    f = Film(center=1.0 + C.PITCH / 2, width=36.9 + C.PITCH, neighbors=False,
             clear=((left + C.PITCH - 0.6, left + C.PITCH), (right, right + 0.6)))
    d = decide(analysis(f), roll(), AUTO)
    assert d.confidence is REVIEW and P.SMALL_MARGIN in d.reasons
    assert min(d.box.left.score, d.box.right.score) > C.STRONG  # 縁は両方とも確か


@pytest.mark.parametrize("error", [0.6, 1.2, 2.3, -1.0])
def test_wrong_phase_needs_review(plain, error):
    """ロール値が狂っていても、誤った枠を確かなものとして出さない"""
    f, a = plain
    d = decide(a, roll(phi=f.center + error), AUTO)
    assert side_errors(d, f) < 0.05 or d.confidence is REVIEW
    if abs(error) > 2:  # これより近ければ、位相を狂わせても正しい縁に届く
        assert P.DISAGREE in d.reasons


# ---------------------------------------------------------------- コマ長の範囲と、単独判定との食い違い


@pytest.mark.parametrize("width, near_roll", [(35.6, True), (35.8, True), (36.0, False), (36.4, False), (37.6, False), (37.8, True)])
def test_search_range_follows_a_distant_width(width, near_roll):
    """ロールのコマ長が既定の範囲(36.2〜37.4)から大きく外れたときだけ、その前後0.3mmを探す"""
    assert P._search_widths(width) == ((width - 0.3, width + 0.3) if near_roll else C.COARSE_WIDTHS)


@pytest.mark.parametrize("shift", [-1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0])
def test_camera_with_short_frames(shift):
    """コマ長が既定の範囲より短く、コマの間隔も一定でないカメラ(fs005)。片側を見失わないこと"""
    f = Film(width=35.4, center=1.0 + shift)
    d = decide(analysis(f), roll(width=35.4), AUTO)
    assert (d.confidence, d.reasons) == (HIGH, ())
    assert sources(d) == (MEASURED,) * 4 and errors(d, f).max() < 0.05 and side_errors(d, f) < 0.05


@pytest.mark.parametrize("away", [0.5, 0.8, 0.95, 1.1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_edge_a_little_outside_the_range_is_not_bent(away, sign):
    """縁が精密化の範囲(±0.7mm)の少し外にあっても、傾きと弓で無理に届かせず、まっすぐなまま見つける"""
    f = Film()
    s = ln_strip(f)
    t = np.array([-1.0, 0.0, 1.0])
    for e, true in zip(refine_lr(s, f.u[0], f.center + sign * away, f.width), refine_lr(s, f.u[0], f.center, f.width)):
        assert np.abs(e.at(t) - true.at(t)).max() < 0.06 and e.score == pytest.approx(true.score, abs=0.01)


def test_second_fit_needs_a_clear_edge():
    """縁のない所では、当てはめ直した結果を使わない(弱い線を追いかけない)"""
    f = Film(left_step=0.0, neighbors=False)
    s = ln_strip(f)
    for shift in np.arange(-3, 3.1, 0.25):
        start = f.center + shift - f.width / 2
        left, _ = refine_lr(s, f.u[0], f.center + shift, f.width)
        assert abs(left.pos - start) <= C.LR_RANGE + 1e-6 and left.score < C.STRONG


def test_bowed_edge_near_the_end_of_the_range_is_kept():
    """弓の大きい縁は、当てはめ直しの狭い範囲では表せない。得点が下がるなら、元の縁を使う"""
    f = Film()
    s = ln_strip(f)
    v = V0 + (np.arange(len(s)) + 0.5) / PPM
    bend = 0.35 * (1 - np.clip((v - 14.1) / 11.9, -1, 1) ** 2)
    bent = np.stack([np.roll(row, round(x * PPM)) for row, x in zip(s, bend)])
    for e, true in zip(refine_lr(bent, f.u[0], f.center + 0.6, f.width), refine_lr(bent, f.u[0], f.center, f.width)):
        assert abs(true.bow) == pytest.approx(0.35, abs=0.06)
        assert (e.tilt, e.bow, e.score) == pytest.approx((true.tilt, true.bow, true.score))
        assert e.pos == pytest.approx(true.pos)


def test_solo_position_misled_by_a_line_beside_the_frame():
    """隣のコマとの境の線に、既定の範囲のコマ長がちょうど合ってしまう(0579)。ロールのコマ長で探し直せば正しい"""
    f = Film(width=35.6, left_step=0.25, neighbors=False)
    strip = ln_strip(f)
    u = f.u[0] + (np.arange(strip.shape[1]) + 0.5) / PPM
    strip[:, u < f.center - f.width / 2 - 1.6] += 0.1
    c = coarse(strip, *f.u)
    a = replace(analysis(f), strip=strip.astype(np.float16), coarse_c=c.center, coarse_margin=c.margin)
    assert abs(a.coarse_c - f.center) > C.AGREE  # この試験が、単独判定の誤りを作れていること
    d = decide(a, roll(width=35.6), AUTO)
    assert (d.confidence, d.reasons) == (HIGH, ()) and side_errors(d, f) < 0.1


def test_manual_center_of_a_camera_with_short_frames():
    """手動の位置から探すときも、ロールのコマ長に合わせる"""
    f = Film(width=34.9)
    a = analysis(f)
    d = decide(a, roll(width=34.9, phi=3.0), FrameSettings(center_px=u_to_px(a.map, 1.3)))
    assert d.confidence is HIGH and errors(d, f).max() < 0.05


def test_disagreement_is_settled_by_the_width_of_the_roll(plain):
    """単独判定だけが別の所を見つけたときは、ロールのコマ長だけで探し直して同じ位置になれば、要確認にしない"""
    f, a = plain
    d = decide(replace(a, coarse_c=a.coarse_c + 5), roll(), AUTO)
    assert (d.confidence, d.reasons) == (HIGH, ()) and errors(d, f).max() < 0.03


@pytest.mark.parametrize("film, width", [
    (Film(left_step=0.0), 36.9),  # 片側は推定した縁
    (Film(width=36.4), 36.9),  # 両側とも確かだが、コマ長がロールと0.5mm違う
], ids=["推定した縁", "コマ長が違う"])
def test_disagreement_stays_without_two_matching_edges(film, width):
    """左右とも測れてコマ長も合うのでなければ、探し直しが一致しても信じない"""
    a = analysis(film)
    before = decide(a, roll(width=width), AUTO)
    assert before.confidence is not REVIEW
    d = decide(replace(a, coarse_c=a.coarse_c + 5), roll(width=width), AUTO)
    assert (d.confidence, d.reasons) == (REVIEW, (*before.reasons, P.DISAGREE))


def test_weak_measured_edge_does_not_settle_the_disagreement(plain):
    """得点0.12未満の縁は、測れたことにしない"""
    _, a = plain
    strip = a.strip.astype(np.float32)
    left, right = a.box0.left, a.box0.right
    assert P._found_again(strip, a, left, right, 36.9)
    assert not P._found_again(strip, a, replace(left, score=0.11), right, 36.9)
    assert not P._found_again(strip, a, left, replace(right, source=INFERRED), 36.9)


def test_disagreement_stays_when_the_second_search_disagrees(plain):
    """左右とも測れてコマ長も合っていても、位相を使わない探し直しが別の所を選べば、位相の方を疑う"""
    _, a = plain
    strip = a.strip.astype(np.float32)
    left, right = (replace(e, pos=e.pos + C.PITCH) for e in (a.box0.left, a.box0.right))
    assert not P._found_again(strip, a, left, right, 36.9)


def test_without_phase(plain):
    f, a = plain
    d = decide(a, roll(phi=None), AUTO)
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.NO_PHASE,))
    assert errors(d, f).max() < 0.03


def test_weak_top_and_bottom_come_from_the_roll():
    f = Film(tb_step=0)
    d = decide(analysis(f), roll(top=1.5, bottom=26.5), AUTO)
    assert (d.confidence, d.reasons) == (ESTIMATED, (P.TB_FROM_ROLL,))
    assert sources(d) == (MEASURED, MEASURED, ROLL, ROLL)
    assert (d.box.top.mean, d.box.bottom.mean) == (1.5, 26.5)


def test_columns_beside_the_holes_are_not_used():
    """送り穴の横は、光がにじんで縁がずれて見える"""
    f = Film(halation=0.2)
    d = decide(analysis(f), roll(), AUTO)
    assert d.confidence is HIGH and errors(d, f).max() < 0.03


def test_line_inside_the_holes_is_not_an_edge():
    """送り穴の範囲に0.1mmを超えて食い込む線は、像の縁ではない"""
    e = solo("a", 1.0).box0.top
    assert P._settle_tb(replace(e, pos=1.31), 1.6, is_top=True).source is MEASURED
    assert P._settle_tb(replace(e, pos=1.29), 1.6, is_top=True).source is ROLL
    assert P._settle_tb(replace(e, pos=1.45, tilt=0.2), 1.6, is_top=True).source is ROLL
    assert P._settle_tb(replace(e, pos=26.86), 26.45, is_top=False).source is MEASURED
    assert P._settle_tb(replace(e, pos=26.88), 26.45, is_top=False).source is ROLL


@pytest.mark.parametrize("bad", [dict(rms_mm=0.16), dict(shear_deg=6.1)])
def test_bad_lattice_needs_review(plain, bad):
    _, a = plain
    d = decide(replace(a, lattice=replace(GOOD_LATTICE, **bad)), roll(), AUTO)
    assert (d.confidence, d.reasons) == (REVIEW, (P.BAD_LATTICE,))


def test_weak_edge_and_different_width():
    """弱い縁があり、コマ長が0.4mm超違えば要確認。縁が両方とも確かなら、違ってもよい"""
    f = Film(width=36.4)
    a = analysis(f)
    assert decide(a, roll(), AUTO).confidence is HIGH
    b = analysis(replace(f, left_step=0.25))
    d = decide(b, roll(), AUTO)
    assert C.WEAK <= d.box.left.score < C.STRONG  # この試験が、弱い縁を作れていること
    assert (d.confidence, d.reasons) == (REVIEW, (P.WEAK_AND_WIDTH,))
    assert decide(b, roll(width=36.4), AUTO).confidence is HIGH


def test_top_and_bottom_without_usable_columns():
    """コマの範囲が帯の外なら、測ったことにせず仮置きとする。最終決定ではロール値になる"""
    f = Film()
    found = refine_tb(ln_strip(f), f.u[0], 100.0, 136.9, 1.5, 26.5, C.TB_RANGE)
    assert [(e.pos, e.score, e.source) for e in found] == [(1.5, 0.0, PLACEHOLDER), (26.5, 0.0, PLACEHOLDER)]
    assert P._settle_tb(found[0], 1.5, is_top=True).source is ROLL


# ---------------------------------------------------------------- ログ


def test_log_of_a_decision(plain, caplog):
    """孔数・残差・列ずれ・向き・四辺の得点・確信度・理由を、コマごとに残す(9章)"""
    _, a = plain
    a = replace(a, lattice=replace(GOOD_LATTICE, n_holes=23, rms_mm=0.0124, row_shift=-1))
    with caplog.at_level(logging.INFO, logger=P.__name__):
        d = decide(a, roll(), AUTO)
    b = d.box
    for part in ("a.png", "孔23", "残差0.012mm", "列ずれ-1", "逆向き=False", "手動の中心=なし", "切り口=なし", "high", "四辺とも整合",
                 f"左{b.left.score:.2f} 右{b.right.score:.2f} 上{b.top.score:.2f} 下{b.bottom.score:.2f}"):
        assert part in caplog.text
    assert "範囲の端" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=P.__name__):
        d = decide(a, roll(phi=None), FrameSettings(center_px=u_to_px(a.map, 1.25)))
    assert "手動の中心=1.25" in caplog.text and "estimated" in caplog.text and P.NO_PHASE in caplog.text


@pytest.mark.parametrize("width, logged", [(36.0, True), (36.9, False), (37.6, True)])
def test_log_of_the_width_limit(width, logged, caplog):
    a = analysis(Film(width=width))
    with caplog.at_level(logging.INFO, logger=P.__name__):
        decide(a, roll(width=width), AUTO)
    assert ("範囲の端" in caplog.text) == logged


# ---------------------------------------------------------------- 端が写っていない


def cut_film(left=None, right=None) -> Film:
    """縁の外側に残す余白 [mm]。負なら縁が写真の外。None なら十分に写っている"""
    c, half = 1.0, 36.9 / 2
    return Film(u=(-29.0 if left is None else round(c - half - left, 3),
                   29.0 if right is None else round(c + half + right, 3)))


@pytest.mark.parametrize("margin", [-2.5, -1.5, -1.0, -0.5, -0.3, 0.0])
@pytest.mark.parametrize("sides", ["left", "right", "both"])
def test_edge_outside_the_photo(margin, sides):
    f = cut_film(*{"left": (margin, None), "right": (None, margin), "both": (margin, margin)}[sides])
    d = decide(analysis(f), roll(), AUTO)
    assert d.confidence is REVIEW
    assert P.CUT in d.reasons


def test_room_to_the_edge_of_the_photo():
    """縁が確かなら、写真の端のすぐ内側でもよい。確かでなければ0.8mmの余裕が要る"""
    b = solo("a", 1.0).box0
    weak = replace(b.left, score=0.29)
    far = replace(b.left, pos=b.left.pos + 0.5)  # 反対側から予想した位置と0.4mm超違う
    for left, room, cut in ((b.left, 0.1, False), (b.left, -0.1, True), (weak, 0.7, True), (weak, 0.9, False),
                            (far, 0.7, True), (far, 0.9, False)):
        assert P._is_cut(left, b.right, 36.9, (b.left.mid - room, 29.0)) is cut, (left, room)
        # 左右を入れ替えた場合
        r = replace(left, pos=-left.pos)
        assert P._is_cut(replace(b.right, pos=-b.right.pos), r, 36.9, (-29.0, -b.left.mid + room)) is cut


@pytest.mark.parametrize("sides", ["left", "right", "both"])
def test_edges_with_enough_margin(sides):
    f = cut_film(*{"left": (2, None), "right": (None, 2), "both": (2, 2)}[sides])
    d = decide(analysis(f), roll(), AUTO)
    assert d.confidence is HIGH
    assert errors(d, f).max() < 0.03


# ---------------------------------------------------------------- 置いた向き


@pytest.mark.parametrize("phi", [0.6, 1.0, 2.2])
def test_turned_frame(phi):
    """180度回して置いたコマは、逆向きの位相と上下辺で判定する"""
    r = roll(phi=phi, top=1.50, bottom=26.30, turned=("ほかのコマ",))
    same = Film(center=phi, top=1.50, bottom=26.30)
    other = Film(center=-phi, top=C.ROW_GAP - 26.30, bottom=C.ROW_GAP - 1.50)
    for f, turned in ((same, False), (other, True)):
        d = decide(analysis(f), r, AUTO)
        assert (d.confidence, d.turned) == (HIGH, turned)
        assert errors(d, f).max() < 0.04


@pytest.mark.parametrize("phi", [0.0, None])
def test_equal_misfit_means_the_majority(phi):
    """位相でも上下辺でも向きを区別できないときは、多い方の向きとする"""
    d = decide(analysis(Film(center=0.0, tb_step=0)), roll(phi=phi, top=1.50, bottom=26.30, turned=("x",)), AUTO)
    assert not d.turned
    assert (d.box.top.pos, d.box.bottom.pos) == (1.50, 26.30)


@pytest.mark.parametrize("turned", [False, True])
def test_side_without_edges_is_not_a_better_fit(turned):
    """コマ送りが乱れて位相がどちらの向きとも合わないときは、上下辺で決める。

    上下辺は向きごとに違う範囲を探す。辺が見つからなかった向きを「ずれがない」と数えると、
    辺がぴったり合う向きの方が、わずかなずれの分だけ負ける(fs006 の 0601)
    """
    r = roll(phi=1.2, top=1.73, bottom=25.96, turned=("x",))
    f = Film(center=2.375, top=1.77, bottom=25.92)
    if turned:
        f = replace(f, center=-f.center, top=C.ROW_GAP - f.bottom, bottom=C.ROW_GAP - f.top)
    a = analysis(f)
    for way, found in ((r, not turned), (P.turned_roll(r), turned)):  # 辺が見つかるのは、正しい向きだけ
        edges = refine_tb(a.strip.astype(np.float32), a.u0, f.center - 18.45, f.center + 18.45, way.top, way.bottom, C.TB_RANGE)
        assert all((e.score >= C.ROLL_TB) == found for e in edges)
    d = decide(a, r, FrameSettings(center_px=u_to_px(a.map, f.center)))
    assert (d.confidence, d.turned) == (HIGH, turned)
    assert errors(d, f).max() < 0.04


def test_turned_frame_in_a_roll_without_others():
    """逆向きのコマが基準になければ、逆向きは考えない。位相が合わないので要確認になる"""
    f = Film(center=-1.0)
    d = decide(analysis(f), roll(), AUTO)
    assert not d.turned and d.confidence is REVIEW


# ---------------------------------------------------------------- 手動の位置


@pytest.mark.parametrize("phi", [0.0, 2.0, 3.0, None])
def test_manual_center_ignores_the_phase(plain, phi):
    """ロールの位相と合わない位置でも、正しい中心を指定すれば正しい枠になる"""
    f, a = plain
    s = FrameSettings(center_px=u_to_px(a.map, f.center + 0.3))
    d = decide(a, roll(phi=phi), s)
    assert errors(d, f)[:2].max() < 0.03
    assert P.DISAGREE not in d.reasons and P.SMALL_MARGIN not in d.reasons
    assert d.confidence is (ESTIMATED if phi is None else HIGH)


def test_manual_center_moves_the_frame(plain):
    _, a = plain
    d = decide(a, roll(), FrameSettings(center_px=u_to_px(a.map, 1.0 + 2 * C.PITCH)))
    assert abs(d.box.center - (1.0 + 2 * C.PITCH)) < C.PHASE_TOL + 2 * C.LR_RANGE
    assert d.confidence is REVIEW


@pytest.mark.parametrize("u", [-60.0, -25.0, 25.0, 60.0])
def test_manual_center_far_away(plain, u):
    """探す範囲の外を指定されても、反対側へ飛ばず、止まりもしない"""
    _, a = plain
    d = decide(a, roll(), FrameSettings(center_px=u_to_px(a.map, u)))
    assert d.box.center * np.sign(u) > 15
    assert d.confidence is REVIEW


def test_saved_center_survives_a_shift_of_the_origin(plain):
    """格子の原点が1孔ずれても、元画像の座標で保存した位置から同じ枠になる"""
    _, a = plain
    s = FrameSettings(center_px=u_to_px(a.map, 1.2))
    shifted = replace(a, map=film_map((1500.0 - C.PITCH * 40, 200.0)), u0=a.u0 + C.PITCH, u1=a.u1 + C.PITCH,
                      visible=tuple(x + C.PITCH for x in a.visible), coarse_c=a.coarse_c + C.PITCH)
    assert u_to_px(shifted.map, 1.2 + C.PITCH) == pytest.approx(s.center_px)
    b0, b1 = decide(a, roll(), s).box, decide(shifted, roll(), s).box
    assert (b1.left.mid - b0.left.mid, b1.right.mid - b0.right.mid) == pytest.approx((C.PITCH, C.PITCH))
    assert (b1.top.mean, b1.bottom.mean) == pytest.approx((b0.top.mean, b0.bottom.mean))


@pytest.mark.parametrize("offsets", [{"L": -0.5, "B": 0.25}, {"T": -0.2, "R": 0.4}, {"L": 1, "R": 2, "T": 3, "B": 4}])
def test_edge_offsets_are_added_last(plain, offsets):
    _, a = plain
    base = decide(a, roll(), AUTO)
    d = decide(a, roll(), FrameSettings(edge_offset_mm=offsets))
    for k, side in {"L": "left", "R": "right", "T": "top", "B": "bottom"}.items():
        before, after = getattr(base.box, side), getattr(d.box, side)
        if k in offsets:
            assert after == replace(before, pos=before.pos + offsets[k], source=EdgeSource.MANUAL)
        else:
            assert after == before
    assert (d.confidence, d.reasons) == (base.confidence, base.reasons)


def test_failed_frame():
    a = failed("f.png")
    d = decide(a, roll(), AUTO)
    assert (d.box, d.confidence, d.reasons) == (None, Confidence.FAILED, ("失敗",))
    assert candidates(a, roll(), d) == []


# ---------------------------------------------------------------- 候補


def test_candidates_follow_the_phase(plain):
    _, a = plain
    c = candidates(a, roll(), decide(a, roll(), AUTO))
    assert np.allclose(np.diff(c), C.PITCH)
    assert min(abs(x - 1.0) for x in c) < 1e-9
    assert len(c) == 7 and max(map(abs, c)) <= C.CANDIDATE_RANGE


def test_candidates_include_the_solo_position(plain):
    """ロール値が合わないコマは、単独判定の位置が正しいことが多い"""
    f, a = plain
    r = roll(phi=3.0)
    c = candidates(a, r, decide(a, r, AUTO))
    assert a.coarse_c in c and len(c) == 8
    best = min(c, key=lambda u: abs(u - f.center))
    d = decide(a, r, FrameSettings(center_px=u_to_px(a.map, best)))
    assert errors(d, f)[:2].max() < 0.03


def test_candidates_of_both_orientations(plain):
    _, a = plain
    r = roll(phi=1.0, turned=("x",))
    d = decide(a, r, AUTO)
    c = candidates(a, r, d)
    assert any(abs(x - 1.0) < 1e-9 for x in c) and any(abs(x + 1.0) < 1e-9 for x in c)
    # 2つの向きが重なるときは、そのコマの向きの位置だけを残す
    near = roll(phi=2.3, turned=("x",))
    for turned, phase in ((False, 2.3), (True, -2.3)):
        c = candidates(replace(a, coarse_c=phase), near, replace(d, turned=turned))
        assert np.allclose(np.diff(c), C.PITCH) and any(abs(x - phase) < 1e-9 for x in c)


def test_candidates_without_phase(plain):
    _, a = plain
    r = roll(phi=None)
    c = candidates(a, r, decide(a, r, AUTO))
    assert a.coarse_c in c and np.allclose(np.diff(c), C.PITCH)


def test_brighter_picture_is_penalized():
    """縁の外の方が暗い所は、強さが同じなら、縁らしさ1に対して1.5倍の減点になる"""
    assert np.allclose(_vote(np.array([0.1, 0.02, 0.0, -0.02, -0.1])), [1, 0.5, 0, -0.75, -1.5])
