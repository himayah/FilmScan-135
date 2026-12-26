"""コマごとの処理の流れ。第1パス(analyze)と第2パス(decide)(設計書2章、4.7)。"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..core.exceptions import FilmScanError
from ..core.models import (
    Confidence,
    EdgeCurve,
    EdgeSource,
    FrameAnalysis,
    FrameBox,
    FrameDecision,
    FrameSettings,
    RollValues,
)
from . import constants as C
from .film_end import cover_film_ends
from .frame_finder import coarse, refine_lr, refine_tb
from .lattice import fit_lattice, px_to_film, wrap
from .loader import encoded_gray, load_rgb
from .roll import lattice_ok, misfit, trusted_mean, turned_roll
from .strip import detection_strip, u_range, visible_range

log = logging.getLogger(__name__)

# 判定の理由。画面では、これを見出しにして利用者向けの文言に置き換える(GUI設計書5.4)
LEFT_INFERRED = "左辺は反対側とロールのコマ長から推定"
RIGHT_INFERRED = "右辺は反対側とロールのコマ長から推定"
WEAK_EDGES = "左右の縁がどちらも弱い(ほぼ未露光・かぶり等)"
SMALL_MARGIN = "次点の位置と得点差が小さい"
DISAGREE = "単独判定とロール位相を使った判定が異なる"
CUT = "コマの端が写真に写っていない"
LEFT_AT_END = "左辺はフィルムの切り口と重なるので、反対側とロールのコマ長から推定"
RIGHT_AT_END = "右辺はフィルムの切り口と重なるので、反対側とロールのコマ長から推定"
FILM_CUT = "コマの途中でフィルムが切れている"
END_DISAGREE = "フィルムの切り口の近くで、縁の位置がコマ長と合わない"
END_HIDDEN = "コマの縁がフィルムの切り口に隠れている疑いがある"
WEAK_AND_WIDTH = "片側の縁が弱く、コマ長がほかのコマと違う"
TB_FROM_ROLL = "上下辺ともロール値"
NO_PHASE = "ロールの基準を求められない"
BAD_LATTICE = "送り穴の並びが規格と合わない"


# ---------------------------------------------------------------- 第1パス


def analyze(path: Path) -> FrameAnalysis:
    """1枚の写真を、ほかのコマを見ずに解析する。例外は出さず、失敗は error に入れる"""
    path = Path(path)
    size = None
    try:
        gray = encoded_gray(load_rgb(path))
        size = (gray.shape[1], gray.shape[0])
        return _analyze(path, gray)
    except FilmScanError as ex:
        log.warning("%s 解析に失敗: %s", path.name, ex)
        error = ex.user_message
    except Exception:  # 1枚の失敗で、ほかのコマの処理を止めない
        log.exception("%s 解析に失敗", path.name)
        error = FilmScanError.user_message
    return FrameAnalysis(path.name, path, size, None, None, None, None, None, None, None, None, None, error)


def _analyze(path: Path, gray: np.ndarray) -> FrameAnalysis:
    m, info = fit_lattice(gray)
    u0, u1 = u_range(m, gray.shape)
    visible = visible_range(m, gray.shape)
    strip, film = cover_film_ends(detection_strip(gray, m, u0, u1), u0, visible)
    c = coarse(strip, u0, u1)
    left, right = refine_lr(strip, u0, c.center, c.width)
    top, bottom = refine_tb(strip, u0, left.mid, right.mid, C.FRAME_TOP, C.FRAME_BOTTOM, C.TB_RANGE_SOLO)
    return FrameAnalysis(
        frame_id=path.name,
        path=path,
        size=(gray.shape[1], gray.shape[0]),
        map=m,
        lattice=info,
        u0=u0,
        u1=u1,
        visible=visible,
        strip=strip.astype(np.float16),
        coarse_c=c.center,
        coarse_margin=c.margin,
        box0=FrameBox(left, right, top, bottom),
        film=film,
    )


# ---------------------------------------------------------------- 第2パス


def decide(a: FrameAnalysis, roll: RollValues, s: FrameSettings) -> FrameDecision:
    """ロール値を使った最終決定。s のうち使うのは center_px と edge_offset_mm だけ"""
    if a.map is None:
        return FrameDecision(None, Confidence.FAILED, (a.error,))
    strip = a.strip.astype(np.float32)
    near = None if s.center_px is None else float(px_to_film(a.map, s.center_px)[0, 0])
    ways = [roll, turned_roll(roll)] if roll.turned else [roll]
    c = coarse(strip, a.u0, a.u1, [w.phi for w in ways if w.phi is not None], near, _search_widths(roll.width))

    left, right = refine_lr(strip, a.u0, c.center, c.width)
    weakest = min(left.score, right.score)  # 置き換える前の得点
    left, right, conf, reasons = _settle_lr(left, right, c.center, roll.width)
    review = [WEAK_EDGES] if conf is Confidence.REVIEW else []
    left, right, inferred, doubts = _settle_film_end(left, right, roll.width, a.film)
    if inferred:
        conf, reasons = Confidence.ESTIMATED, inferred
    review += doubts
    if near is None and c.margin < C.MARGIN_MIN:
        review.append(SMALL_MARGIN)
    if near is None and abs(c.center - a.coarse_c) >= C.AGREE and not _found_again(strip, a, left, right, roll.width):
        review.append(DISAGREE)

    top, bottom, turned = _find_tb(strip, a.u0, left, right, ways)
    if _is_cut(left, right, roll.width, a.visible):
        review.append(CUT)
    if (conf is Confidence.HIGH and not review and weakest < C.STRONG
            and abs(right.mid - left.mid - roll.width) > C.WEAK_WIDTH):
        review.append(WEAK_AND_WIDTH)

    way = ways[turned]
    top, bottom = _settle_tb(top, way.top, is_top=True), _settle_tb(bottom, way.bottom, is_top=False)
    if conf is Confidence.HIGH and not review:
        if top.source is bottom.source is EdgeSource.ROLL:
            conf = Confidence.ESTIMATED
            reasons.append(TB_FROM_ROLL)
        elif roll.phi is None:
            conf = Confidence.ESTIMATED
            reasons.append(NO_PHASE)
    if not lattice_ok(a.lattice):
        review.append(BAD_LATTICE)
    if review:
        conf = Confidence.REVIEW

    box = move_edges(FrameBox(left, right, top, bottom), s.edge_offset_mm)
    d = FrameDecision(box, conf, (*reasons, *review), turned)
    _log_decision(a, d, c, near)
    return d


def _roll_widths(width: float) -> tuple[float, float]:
    return width - C.COARSE_ROLL, width + C.COARSE_ROLL


def _search_widths(width: float) -> tuple[float, float]:
    """粗探索のコマ長の範囲。ロールのコマ長が既定の範囲から大きく外れたカメラでだけ、ロールのコマ長の前後にする。

    いつもロールのコマ長に合わせると、フォルダの中にコマ長の違うコマがあるときに誤る
    """
    lo, hi = _roll_widths(width)
    away = hi < C.COARSE_WIDTHS[0] or lo > C.COARSE_WIDTHS[1]
    return (lo, hi) if away else C.COARSE_WIDTHS


def _found_again(strip: np.ndarray, a: FrameAnalysis, left: EdgeCurve, right: EdgeCurve, width: float) -> bool:
    """単独判定と食い違ったコマで、位相を使わず、ロールのコマ長だけで探し直しても同じ位置になるか。

    単独判定は、既定の範囲と違うコマ長のコマや、隣のコマの縁で誤ることがある。ただし、ロール値の方が
    誤っているかもしれないので、左右とも測れていて、コマ長も合うときだけ信じる(推定した縁は、コマ長が合って当たり前)
    """
    if not (left.source is right.source is EdgeSource.MEASURED and min(left.score, right.score) >= C.WEAK
            and abs(right.mid - left.mid - width) <= C.WEAK_WIDTH):
        return False
    c = coarse(strip, a.u0, a.u1, widths=_roll_widths(width))
    l, r = refine_lr(strip, a.u0, c.center, c.width)
    return abs((l.mid + r.mid) - (left.mid + right.mid)) / 2 < C.AGREE


def _settle_lr(left: EdgeCurve, right: EdgeCurve, center: float, width: float,
               ) -> tuple[EdgeCurve, EdgeCurve, Confidence, list[str]]:
    """弱い縁を、反対側の縁とロールのコマ長で置き換える。両方とも弱ければ仮置きして要確認"""
    if max(left.score, right.score) < C.STRONG:
        def place(e, u):
            return replace(e, pos=u, tilt=0.0, bow=0.0, source=EdgeSource.PLACEHOLDER) if e.score < C.WEAK else e

        return place(left, center - width / 2), place(right, center + width / 2), Confidence.REVIEW, []

    wide = abs(right.mid - left.mid - width) > C.WIDTH_TOL

    def unreliable(e, other):
        return e.score < C.WEAK or (wide and e.score < C.STRONG and e.score < other.score)

    def infer(e, other, sign):  # 弓なりは左右で逆向きなので、中央の位置から決める
        return EdgeCurve(other.mid + sign * width + other.bow, 0.0, -other.bow, e.score, EdgeSource.INFERRED)

    # 片方は必ず STRONG 以上なので、置き換えるのは多くても片方だけ
    if unreliable(left, right):
        return infer(left, right, -1), right, Confidence.ESTIMATED, [LEFT_INFERRED]
    if unreliable(right, left):
        return left, infer(right, left, 1), Confidence.ESTIMATED, [RIGHT_INFERRED]
    return left, right, Confidence.HIGH, []


def _settle_film_end(left: EdgeCurve, right: EdgeCurve, width: float, film: tuple[float, float],
                     ) -> tuple[EdgeCurve, EdgeCurve, list[str], list[str]]:
    """切り口と重なる縁を、反対側の縁とコマ長から決める。(左, 右, 推定した理由, 要確認の理由)

    切り口より外は塗りつぶしてあるので、重なった縁は見えない。切り口から離れて測れている縁は置き換えない
    (フォルダの中にコマ長の違うコマがあると、推定の方が外れるため)。
    切り口のある側の縁を確かめられないまま、その側や反対側を推定した枠は、要確認にする
    """
    sides = ((left, right, -1, film), (right, left, 1, film[::-1]))
    settled, inferred, doubts = [left, right], [], []

    def clear(e, sign, limit):  # 切り口に邪魔されずに測れている
        return e.source is EdgeSource.MEASURED and sign * (limit - e.mid) > C.END_BLUR

    for i, (e, other, sign, (limit, far_limit)) in enumerate(sides):
        if other.source is not EdgeSource.MEASURED or other.score < C.STRONG:
            continue
        expected = other.mid + sign * width
        over = sign * (expected - limit)  # 切り口から外へ出た量
        if over <= -C.END_BLUR:  # 推定した位置は切り口から離れているので、そこに縁があれば測れる
            if np.isfinite(limit) and e.score < C.STRONG:
                doubts.append(END_HIDDEN)
            continue
        if over > C.END_OVER:
            doubts.append(FILM_CUT)
        elif not clear(other, -sign, far_limit):  # 1コマだけの切れ端で、両側とも切り口と重なる
            doubts.append(END_DISAGREE)
        elif clear(e, sign, limit) and e.score >= C.STRONG:
            if abs(e.mid - expected) > C.WEAK_WIDTH:
                doubts.append(END_DISAGREE)
        elif not (clear(e, sign, limit) and e.score >= C.WEAK and abs(e.mid - expected) < C.END_NEAR):
            # フィルムの外には出さない。塗りつぶした所より内側にも置かない(そこにあれば見える)
            u = limit + sign * min(max(over, -C.END_RIM), 0.0)
            settled[i] = EdgeCurve(u + other.bow, 0.0, -other.bow, e.score, EdgeSource.INFERRED)
            inferred.append(LEFT_AT_END if sign < 0 else RIGHT_AT_END)
    for e, far_limit in zip(settled, film[::-1]):  # もとにした縁が本物でなく、本物は切り口に隠れているかもしれない
        if e.source is EdgeSource.INFERRED and np.isfinite(far_limit):
            doubts.append(END_HIDDEN)
    return settled[0], settled[1], inferred, list(dict.fromkeys(doubts))


def _find_tb(strip: np.ndarray, u0: float, left: EdgeCurve, right: EdgeCurve, ways: list[RollValues],
             ) -> tuple[EdgeCurve, EdgeCurve, bool]:
    """上下辺と、180度回して置かれたコマかどうか。向きは、位相と上下辺が合う方(同じなら多い方)"""
    center = (left.mid + right.mid) / 2
    found = []
    for w in ways:
        top, bottom = refine_tb(strip, u0, left.mid, right.mid, w.top, w.bottom, C.TB_RANGE)
        found.append((misfit(w, center, trusted_mean(top), trusted_mean(bottom)), top, bottom))
    turned = len(found) > 1 and bool(found[1][0] < found[0][0])
    _, top, bottom = found[turned]
    return top, bottom, turned


def _is_cut(left: EdgeCurve, right: EdgeCurve, width: float, visible: tuple[float, float]) -> bool:
    """左右のどちらかの縁が写真の外にある疑い。そのときは、内側の別の線を縁と間違えている"""
    lo, hi = visible
    for e, other, sign in ((left, right, -1), (right, left, 1)):
        found = e.mid
        expected = other.mid + sign * width if other.source is EdgeSource.MEASURED else found
        sure = e.score >= C.STRONG and abs(found - expected) <= C.WEAK_WIDTH
        room = min(u - lo if sign < 0 else hi - u for u in (found, expected))
        if room < (0 if sure else C.CUT_TOL):
            return True
    return False


def _settle_tb(e: EdgeCurve, roll_pos: float, is_top: bool) -> EdgeCurve:
    """弱い線と、送り穴に食い込む線(像の縁ではない)は、ロール値に置き換える"""
    line = e.at(np.linspace(-1, 1, 41))
    hole = C.HOLE_W / 2 - C.INSET
    in_hole = line.min() < hole if is_top else line.max() > C.ROW_GAP - hole
    if e.score < C.TB_USE or in_hole:
        return EdgeCurve(roll_pos, 0.0, 0.0, e.score, EdgeSource.ROLL)
    return e


def move_edges(box: FrameBox, offsets: dict[str, float]) -> FrameBox:
    """手で動かした辺(edge_offset_mm)。検出した位置への加算なので、decide をやり直さずに反映できる"""
    names = {"L": "left", "R": "right", "T": "top", "B": "bottom"}
    moved = {}
    for key, mm in offsets.items():
        e = getattr(box, names[key])
        moved[names[key]] = replace(e, pos=e.pos + mm, source=EdgeSource.MANUAL)
    return replace(box, **moved)


def _log_decision(a: FrameAnalysis, d: FrameDecision, c, near: float | None) -> None:
    b = d.box
    log.info(
        "%s 孔%d 残差%.3fmm 列ずれ%+d 逆向き=%s 手動の中心=%s 切り口=%s 次点との差%.2f 得点 左%.2f 右%.2f 上%.2f 下%.2f %s %s",
        a.frame_id, a.lattice.n_holes, a.lattice.rms_mm, a.lattice.row_shift, d.turned,
        "なし" if near is None else f"{near:.2f}",
        " ".join(f"{k}{x:.2f}" for k, x in zip("左右", a.film) if np.isfinite(x)) or "なし", c.margin,
        b.left.score, b.right.score, b.top.score, b.bottom.score,
        d.confidence.value, " / ".join(d.reasons) or "四辺とも整合",
    )
    if c.at_width_limit:
        log.info("%s 粗探索のコマ長が範囲の端(%.1fmm)", a.frame_id, c.width)


# ---------------------------------------------------------------- 手動で動かすときの候補


def candidates(a: FrameAnalysis, roll: RollValues, d: FrameDecision) -> list[float]:
    """枠を動かすときに吸着する、コマの中心の一覧 [mm]。左から順(4.7)"""
    if a.map is None:
        return []
    ways = [roll]
    if roll.turned:
        ways.append(turned_roll(roll))
        if d.turned:
            ways.reverse()
    starts = [w.phi for w in ways if w.phi is not None] or [a.coarse_c]
    mid = (a.u0 + a.u1) / 2
    found: list[float] = []
    for u in [p + k * C.PITCH for p in starts for k in range(-20, 21)] + [a.coarse_c]:
        # 重なるものは、先に挙げた方(そのコマの向き)だけを残す
        if abs(u - mid) <= C.CANDIDATE_RANGE and all(abs(u - x) >= C.PHASE_TOL for x in found):
            found.append(float(u))
    return sorted(found)
