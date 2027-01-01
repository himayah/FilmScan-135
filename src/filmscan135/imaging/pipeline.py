"""コマごとの処理の流れ。第1パス(analyze)と第2パス(decide)(設計書2章、4.7)。"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cached_property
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
    FrameFormat,
    FrameSettings,
    RollValues,
)
from . import constants as C
from . import quad_pipeline
from .film_end import cover_film_ends, cover_half_ends
from .frame_finder import coarse, refine_lr, refine_tb
from .gap import darkness, gap_widths, is_disputed, refine_pair
from .lattice import fit_lattice, px_to_film, wrap
from .loader import encoded_gray, load_rgb
from .names import frame_name
from .roll import lattice_ok, misfit, trusted_mean, turned_roll
from .row import find_row, whole_frames
from .strip import detection_strip, u_range, visible_range

log = logging.getLogger(__name__)

# 判定の理由。画面では、これを見出しにして利用者向けの文言に置き換える(GUI設計書5.4)
LEFT_INFERRED = "左辺は反対側の縁とロール値から推定"
RIGHT_INFERRED = "右辺は反対側の縁とロール値から推定"
WEAK_EDGES = "左右の縁がどちらも弱い(ほぼ未露光・かぶり等)"
WEAK_BUT_CLEAR = "左右の縁が弱いので、コマの間の素抜けで位置を確かめた"
INFER_CONFLICT = "推定した縁の位置が、コマ長と位相で食い違う"
OWN_LINE = "ほかのコマから決めた縁と違う所に、縁らしい線がある"
NEIGHBOR_CONFLICT = "隣のコマから決めた縁の位置が、コマ長とも位相とも合わない"
NO_WIDTH = "ロールのコマ長を測れていないので、推定した縁を信じられない"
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
END_UNSEEN = "送り穴の外側が写っていないか隠れているので、フィルムの切り口かコマの間かを決められない"
OVERLAP = "同じ写真の隣の枠と重なる"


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
    return _failed(path, path.name, size, error)


def _failed(path: Path, name: str, size: tuple[int, int] | None, error: str, fmt: FrameFormat | None = None) -> FrameAnalysis:
    return FrameAnalysis(name, path, size, None, None, None, None, None, None, None, None, None, error, format=fmt)


def analyze_photo(path: Path, fmt: FrameFormat = C.FULL) -> list[FrameAnalysis]:
    """1枚の写真に写っているコマの解析。通常サイズではいつも1つ。例外は出さず、失敗は error に入れる(1つだけ返す)"""
    if fmt == C.FULL:
        return [analyze(path)]
    path, size = Path(path), None
    try:
        if fmt.film:
            return [quad_pipeline.analyze(path, fmt)]
        gray = encoded_gray(load_rgb(path))
        size = (gray.shape[1], gray.shape[0])
        return _analyze_row(path, gray, fmt)
    except FilmScanError as ex:
        log.warning("%s 解析に失敗: %s", path.name, ex)
        error = ex.user_message
    except Exception:
        log.exception("%s 解析に失敗", path.name)
        error = FilmScanError.user_message
    return [_failed(path, path.name if fmt.single else frame_name(path.name, 1), size, error, fmt)]


def _analyze_row(path: Path, gray: np.ndarray, fmt: FrameFormat) -> list[FrameAnalysis]:
    """写真に全体が写っているコマを、フィルム座標の左から順に。

    反りをならした座標にすると、縁はほぼまっすぐで、コマ送りも規格どおりになる。その後は、コマごとに
    帯を切り出し、通常サイズと同じ方法で縁を測る
    """
    m, info = fit_lattice(gray)
    log.info("%s %s", path.name, info)

    def make_strip():
        u0, u1 = u_range(m, gray.shape)
        visible = visible_range(m, gray.shape)
        return u0, u1, visible, *cover_half_ends(detection_strip(gray, m, u0, u1), u0, visible)

    u0, u1, visible, strip, film, _, _ = make_strip()
    middle = float(px_to_film(m, (gray.shape[1] / 2, gray.shape[0] / 2))[0, 0])
    row = find_row(strip, u0, _seen(film, visible), middle, fmt)
    log.info("%s %s", path.name, row)
    m = replace(m, curl=row.curl)
    u0, u1, visible, strip, film, film_mid, unsure = make_strip()
    found = []
    for n, center in enumerate(whole_frames(row, _seen(film, visible), fmt), 1):
        a, b = max(u0, round(center) - C.ROW_STRIP), min(u1, round(center) + C.ROW_STRIP)
        part = np.ascontiguousarray(strip[:, round((a - u0) * C.STRIP_PPM):round((b - u0) * C.STRIP_PPM)])
        c = coarse(part, a, b, fmt=fmt, around=center)
        left, right = refine_lr(part, a, c.center, c.width)
        top, bottom = refine_tb(part, a, left.mid, right.mid, *fmt.tb, fmt.tb_range[0])
        found.append(FrameAnalysis(
            frame_id=frame_name(path.name, n), path=path, size=(gray.shape[1], gray.shape[0]), map=m, lattice=info,
            u0=float(a), u1=float(b), visible=visible, strip=part.astype(np.float16), coarse_c=c.center,
            coarse_margin=c.margin, box0=FrameBox(left, right, top, bottom), film=film, film_mid=film_mid,
            gaps=gap_widths(part, a, _seen(film, visible), left, right, fmt), format=fmt, around=center, unsure=unsure))
    return found


def _format(a: FrameAnalysis) -> FrameFormat:
    return a.format or C.FULL


def _analyze(path: Path, gray: np.ndarray) -> FrameAnalysis:
    m, info = fit_lattice(gray)
    log.info("%s %s", path.name, info)
    u0, u1 = u_range(m, gray.shape)
    visible = visible_range(m, gray.shape)
    strip, film, film_mid = cover_film_ends(detection_strip(gray, m, u0, u1), u0, visible)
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
        film_mid=film_mid,
        gaps=gap_widths(strip, u0, _seen(film, visible), left, right),
    )


def _seen(film: tuple[float, float], visible: tuple[float, float]) -> tuple[float, float]:
    """フィルムが写っている長手方向の範囲"""
    return max(film[0], visible[0]), min(film[1], visible[1])


# ---------------------------------------------------------------- 第2パス


def _ways(a: FrameAnalysis, roll: RollValues) -> list[RollValues]:
    """そのコマで考える、置いた向きごとのロール値。ハーフ判の向きは、写真ごとにロール値と一緒に決めてある"""
    if not roll.turned:
        return [roll]
    if a.format is None:
        return [roll, turned_roll(roll)]
    return [turned_roll(roll)] if a.frame_id in roll.turned else [roll]


def decide(a: FrameAnalysis, roll: RollValues, s: FrameSettings) -> FrameDecision:
    """ロール値を使った最終決定。s のうち使うのは center_px と edge_offset_mm だけ"""
    if a.map is None:
        return FrameDecision(None, Confidence.FAILED, (a.error,))
    strip = a.strip.astype(np.float32)
    near = None if s.center_px is None else float(px_to_film(a.map, s.center_px)[0, 0])
    ways = _ways(a, roll)
    c = coarse(strip, a.u0, a.u1, [w.phi for w in ways if w.phi is not None], near,
               _search_widths(roll.width, _format(a)), fmt=_format(a), around=a.around)

    left, right = refine_lr(strip, a.u0, c.center, c.width)
    weakest = min(left.score, right.score)  # 置き換える前の得点
    measured = left, right
    left, right, conf, reasons, clash = _settle_lr(left, right, c.center, roll, ways)
    review = [WEAK_EDGES] if conf is Confidence.REVIEW else []
    left, right, inferred, doubts = _settle_film_end(left, right, roll.width, a.film, a.film_mid)
    if inferred:
        conf, reasons = Confidence.ESTIMATED, inferred
    review += doubts
    unsure = []
    if near is None and c.margin < C.MARGIN_MIN:
        unsure.append(SMALL_MARGIN)
    if near is None and abs(c.center - a.coarse_c) >= C.AGREE and not _found_again(strip, a, left, right, roll.width):
        unsure.append(DISAGREE)
    # 切り口の近くの縁は塗りつぶされて見えないので、間を調べても分からない
    if roll.phi is not None and not doubts and not inferred and (unsure or conf is not Confidence.HIGH):
        gap = _Gap(strip, a, roll, ways)
        if conf is Confidence.REVIEW:
            if found := gap.settle_weak(*measured, c.center):
                left, right = found
                conf, reasons, review = Confidence.ESTIMATED, [WEAK_BUT_CLEAR], []
        else:
            left, right, settled, doubt = gap.measure_inferred(left, right, near is not None)
            clash = clash and not settled
            if doubt and near is None and not clash:
                review.append(doubt)
        if not review:
            unsure = gap.settle_doubts(left, right, unsure)
    if clash:
        if not inferred:  # どちらの推定が正しいか分からない。位相の誤りに引かれないよう、コマ長だけで決める
            left, right = _by_width(left, right, roll.width)
        if near is None:
            review.append(INFER_CONFLICT)
    if roll.n_frames < C.ROLL_MIN and EdgeSource.INFERRED in (left.source, right.source):
        review.append(NO_WIDTH)  # コマ長は既定値なので、カメラによっては2mm以上違う
    review += unsure

    top, bottom, turned = _find_tb(strip, a.u0, left, right, ways, _format(a).tb_range[1])
    if _is_cut(left, right, roll.width, a.visible):
        review.append(CUT)
    if (conf is Confidence.HIGH and not review and weakest < C.STRONG
            and abs(right.mid - left.mid - roll.width) > C.WEAK_WIDTH):
        review.append(WEAK_AND_WIDTH)

    way = ways[turned]
    turned = turned or way is not roll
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
    if any(left.mid - C.END_UNSURE < end and start < right.mid + C.END_UNSURE for start, end in a.unsure):
        review.append(END_UNSEEN)
    if review:
        conf = Confidence.REVIEW

    box = move_edges(FrameBox(left, right, top, bottom), s.edge_offset_mm)
    d = FrameDecision(box, conf, (*reasons, *review), turned)
    _log_decision(a, d, c, near)
    return d


def doubt_overlaps(items: Sequence[FrameAnalysis], decisions: Mapping[str, FrameDecision]) -> dict[str, FrameDecision]:
    """同じ写真の枠の中心が近すぎれば、両方とも要確認にした判定。どちらの位置が誤りかは分からない。

    コマごとに探し直すので、像の中の線に引かれると、別々のコマの枠が同じ所に寄ることがある。通常サイズは
    1枚に1コマなので、何も変わらない
    """
    settled, photos = dict(decisions), {}
    for a in items:
        if (d := settled[a.frame_id]).box is not None:
            photos.setdefault(a.path, []).append((d.box.center, a.frame_id))
    for frames in photos.values():
        frames.sort()
        for (u, name), (next_u, next_name) in zip(frames, frames[1:]):
            if next_u - u >= C.ROW_NEAR:
                continue
            log.info("%s と %s の枠が重なる(中心の間隔 %.1fmm)", name, next_name, next_u - u)
            for n in (name, next_name):
                d = settled[n]
                if OVERLAP not in d.reasons:
                    settled[n] = replace(d, confidence=Confidence.REVIEW, reasons=(*d.reasons, OVERLAP))
    return settled


def _roll_widths(width: float) -> tuple[float, float]:
    return width - C.COARSE_ROLL, width + C.COARSE_ROLL


def _search_widths(width: float, fmt: FrameFormat = C.FULL) -> tuple[float, float]:
    """粗探索のコマ長の範囲。ロールのコマ長が既定の範囲から大きく外れたカメラでだけ、ロールのコマ長の前後にする。

    いつもロールのコマ長に合わせると、フォルダの中にコマ長の違うコマがあるときに誤る
    """
    lo, hi = _roll_widths(width)
    away = hi < fmt.widths[0] or lo > fmt.widths[1]
    return (lo, hi) if away else fmt.widths


def _found_again(strip: np.ndarray, a: FrameAnalysis, left: EdgeCurve, right: EdgeCurve, width: float) -> bool:
    """単独判定と食い違ったコマで、位相を使わず、ロールのコマ長だけで探し直しても同じ位置になるか。

    単独判定は、既定の範囲と違うコマ長のコマや、隣のコマの縁で誤ることがある。ただし、ロール値の方が
    誤っているかもしれないので、左右とも測れていて、コマ長も合うときだけ信じる(推定した縁は、コマ長が合って当たり前)
    """
    if not (left.source is right.source is EdgeSource.MEASURED and min(left.score, right.score) >= C.WEAK
            and abs(right.mid - left.mid - width) <= C.WEAK_WIDTH):
        return False
    c = coarse(strip, a.u0, a.u1, widths=_roll_widths(width), fmt=_format(a), around=a.around)
    l, r = refine_lr(strip, a.u0, c.center, c.width)
    return abs((l.mid + r.mid) - (left.mid + right.mid)) / 2 < C.AGREE


def _settle_lr(left: EdgeCurve, right: EdgeCurve, center: float, roll: RollValues, ways: list[RollValues],
               ) -> tuple[EdgeCurve, EdgeCurve, Confidence, list[str], bool]:
    """弱い縁を、反対側の縁とロール値で置き換える。両方とも弱ければ仮置きして要確認。最後の値は、推定が食い違うか"""
    width = roll.width
    if max(left.score, right.score) < C.STRONG:
        def place(e, u):
            return replace(e, pos=u, tilt=0.0, bow=0.0, source=EdgeSource.PLACEHOLDER) if e.score < C.WEAK else e

        return place(left, center - width / 2), place(right, center + width / 2), Confidence.REVIEW, [], False

    wide = abs(right.mid - left.mid - width) > C.WIDTH_TOL

    def unreliable(e, other):
        return e.score < C.WEAK or (wide and e.score < C.STRONG and e.score < other.score)

    # 片方は必ず STRONG 以上なので、置き換えるのは多くても片方だけ
    if unreliable(left, right):
        e, clash = _infer(left, right, -1, roll, ways)
        return e, right, Confidence.ESTIMATED, [LEFT_INFERRED], clash
    if unreliable(right, left):
        e, clash = _infer(right, left, 1, roll, ways)
        return left, e, Confidence.ESTIMATED, [RIGHT_INFERRED], clash
    return left, right, Confidence.HIGH, [], False


def _phase_center(u: float, ways: list[RollValues]) -> float:
    """ロールの位相に合う中心のうち、u に最も近いもの"""
    return min((u - wrap(u - w.phi) for w in ways), key=lambda x: abs(x - u))


def _guesses(other: EdgeCurve, sign: int, roll: RollValues, ways: list[RollValues]) -> tuple[float, float]:
    """反対側の縁 other から決めた、見えない縁の位置。(コマ長から, 位相に合う中心で折り返して)"""
    by_width = other.mid + sign * roll.width
    if roll.phi is None:
        return by_width, by_width
    return by_width, 2 * _phase_center(other.mid + sign * roll.width / 2, ways) - other.mid


def _infer(e: EdgeCurve, other: EdgeCurve, sign: int, roll: RollValues, ways: list[RollValues],
           ) -> tuple[EdgeCurve, bool]:
    """見えない縁 e を、反対側の縁 other から決める。(縁, 2通りの推定が食い違うか)

    コマ長は反りで1枚ごとに変わり、位相はコマ送りの不規則なカメラで変わる。どちらから決めた位置も使い、
    ロールの中でのばらつきが小さい方を重く見る
    """
    by_width, by_phase = _guesses(other, sign, roll, ways)
    a, b = 1 / roll.width_sd**2, 1 / (2 * roll.phase_sd) ** 2
    # 弓なりは左右で逆向きなので、中央の位置から決める
    x = (a * by_width + b * by_phase) / (a + b) + other.bow
    return EdgeCurve(x, 0.0, -other.bow, e.score, EdgeSource.INFERRED), abs(by_width - by_phase) > C.INFER_TOL


def _by_width(left: EdgeCurve, right: EdgeCurve, width: float) -> tuple[EdgeCurve, EdgeCurve]:
    """推定した側の縁を、反対側の縁からロールのコマ長だけ離れた所に置き直す"""
    if left.source is EdgeSource.INFERRED:
        return replace(left, pos=right.mid - width - left.bow), right
    return left, replace(right, pos=left.mid + width - right.bow)


class _Gap:
    """コマとコマの間を手がかりに、弱い縁と、位置の疑いを確かめる(4.7)。ロールの位相があるときだけ使う"""

    def __init__(self, strip: np.ndarray, a: FrameAnalysis, roll: RollValues, ways: list[RollValues]):
        self.strip, self.a, self.roll, self.ways = strip, a, roll, ways

    @cached_property
    def _dark(self) -> tuple[np.ndarray, np.ndarray]:
        a = self.a
        return darkness(self.strip, a.u0, a.u1, _seen(a.film, a.visible), self.roll.width, _format(a), a.around)

    def _clear_at(self, centers: np.ndarray) -> np.ndarray:
        """それぞれの中心の近くに、両側の間が素抜けになる位置があるか"""
        u, dark = self._dark
        clear = u[dark <= C.CLEAR_MAX]
        return (np.abs(centers[:, None] - clear) <= C.CLEAR_TOL).any(1)

    def _only_place(self, center: float) -> bool:
        """ロールの位相に合う位置のうち、両側の間が素抜けになるのはここだけか"""
        u, dark = self._dark
        dark = np.where(np.isnan(dark), np.inf, dark)
        pitch = _format(self.a).pitch
        away = np.abs((u - center + pitch / 2) % pitch - pitch / 2)  # コマはコマ送りごとに並ぶ
        others = (away > C.COARSE_ALT) & (np.min([np.abs(wrap(u - w.phi)) for w in self.ways], 0) < C.PHASE_TOL)
        return bool(dark[away <= C.CLEAR_TOL].min(initial=np.inf) <= C.CLEAR_MAX
                    and dark[others].min(initial=np.inf) >= C.DARK_MIN)

    def _at_end(self, u: float, sign: int) -> bool:
        """フィルムの切り口に近く、塗りつぶされて見えない"""
        return sign * (self.a.film[sign > 0] - u) < C.END_BLUR

    def _beside_neighbor(self, starts: tuple[float, ...], sign: int) -> tuple[EdgeCurve | None, bool, bool]:
        """starts の周りで、隣のコマの縁と間の幅も使って測った縁。(縁, 隣の縁が見えているか, このコマ自身の線と食い違うか)

        はっきりしなければ、縁は None。隣の縁が見えていなければ、このコマの中の線だけで決まった位置で、
        本当の縁とは限らない
        """
        starts = [at for at in starts if not self._at_end(at, sign)]
        if self.roll.gap is None or not starts:
            return None, False, False
        found = [(*refine_pair(self.strip, self.a.u0, at, self.roll.gap, sign), at) for at in starts]
        score, e, at = max(found, key=lambda q: q[0])
        if score < C.PAIR_MIN:
            return None, False, False
        seen = score - e.score >= C.WEAK  # 和から自分の得点を引くと、隣の縁の得点
        return e, seen, is_disputed(self.strip, self.a.u0, at, sign, e)

    def measure_inferred(self, left: EdgeCurve, right: EdgeCurve, manual: bool,
                         ) -> tuple[EdgeCurve, EdgeCurve, bool, str | None]:
        """反対側から推定した縁を、隣のコマの縁から決め直す。(左, 右, 決め直したか, 要確認の理由)

        隣の縁が見えず、このコマの中の線だけで決まった位置は使わない。それが推定した位置と離れていれば、
        どちらが本当の縁か分からない。隣の縁から決めた位置が、コマ長とも位相とも合わなければ、
        このコマだけ間の幅が違うかもしれないので使わない(要確認にしない手動の位置では、そのまま使う)
        """
        sides = {-1: left, 1: right}
        for sign, e in sides.items():
            if e.source is EdgeSource.INFERRED:  # 多くても片側だけ
                found, seen, disputed = self._beside_neighbor(self._starts(e, sides[-sign], sign), sign)
                if not seen:
                    away = found is not None and abs(found.mid - e.mid) > C.PAIR_OWN_TOL + C.TIE
                    return left, right, False, OWN_LINE if away else None
                guesses = _guesses(sides[-sign], sign, self.roll, self.ways)
                if not manual and min(abs(found.mid - x) for x in guesses) > C.WEAK_WIDTH:
                    return left, right, False, NEIGHBOR_CONFLICT
                return *((found, right) if sign < 0 else (left, found)), True, OWN_LINE if disputed else None
        return left, right, False, None

    def _starts(self, e: EdgeCurve, other: EdgeCurve, sign: int) -> tuple[float, ...]:
        """推定した縁 e を探し直す位置。2通りの推定が食い違うときは、その両方"""
        guesses = _guesses(other, sign, self.roll, self.ways)
        return guesses if abs(guesses[0] - guesses[1]) > C.INFER_TOL else (e.mid,)

    def settle_weak(self, left: EdgeCurve, right: EdgeCurve, center: float) -> tuple[EdgeCurve, EdgeCurve] | None:
        """左右とも弱いコマの縁。位相に合う位置のうち、間が素抜けになるのがここだけなら信じる。だめなら None。

        片側の縁だけが外れていても、間は素抜けに見えるので、コマ長も確かめる
        """
        width = self.roll.width
        middle = _phase_center(center, self.ways)
        sides = {}
        for e, sign in ((left, -1), (right, 1)):
            found, seen, disputed = self._beside_neighbor((middle + sign * width / 2,), sign)
            if disputed:  # 隣のコマとこのコマのどちらが正しいか分からない
                return None
            if np.isfinite(self.a.film[sign > 0]):  # 縁が切り口に隠れて、内側の別の線を拾っているかもしれない
                sides[sign] = found if seen else None
            else:
                sides[sign] = found or (e if e.score >= C.WEAK else None)
        for e, sign in ((left, -1), (right, 1)):
            if sides[sign] is None:
                if sides[-sign] is None:
                    return None
                sides[sign], clash = _infer(e, sides[-sign], sign, self.roll, self.ways)
                if clash or np.isfinite(self.a.film[sign > 0]):
                    return None
        left, right = sides[-1], sides[1]
        center = (left.mid + right.mid) / 2
        sure = (abs(right.mid - left.mid - width) <= C.WEAK_WIDTH
                and abs(center - _phase_center(center, self.ways)) < C.PHASE_TOL
                and self._only_place(center))
        return (left, right) if sure else None

    def settle_doubts(self, left: EdgeCurve, right: EdgeCurve, doubts: list[str]) -> list[str]:
        """次点との差と、単独判定との食い違いのうち、間を調べても残るもの。

        片側の縁だけが外れていると、中心のずれは半分になって見逃すので、どちらの疑いでもコマ長を確かめる。
        食い違いは位相の方が誤っているしるしかもしれないので、間が素抜けになる位置の中から、位相を使わずに探し直す
        """
        center = (left.mid + right.mid) / 2
        if not doubts or not self._only_place(center):
            return doubts
        wide = abs(right.mid - left.mid - self.roll.width) > C.WEAK_WIDTH
        if DISAGREE in doubts:
            if wide:
                return [DISAGREE]
            c = coarse(self.strip, self.a.u0, self.a.u1, widths=_roll_widths(self.roll.width), allowed=self._clear_at,
                       fmt=_format(self.a), around=self.a.around)
            if abs(c.center - center) >= C.AGREE or c.margin < C.MARGIN_MIN:
                return [DISAGREE]
        elif wide:
            return doubts
        return []


def _settle_film_end(left: EdgeCurve, right: EdgeCurve, width: float, film: tuple[float, float],
                     film_mid: tuple[float, float]) -> tuple[EdgeCurve, EdgeCurve, list[str], list[str]]:
    """切り口と重なる縁を、反対側の縁とコマ長から決める。(左, 右, 推定した理由, 要確認の理由)

    切り口より外は塗りつぶしてあるので、重なった縁は見えない。切り口から離れて測れている縁は置き換えない
    (フォルダの中にコマ長の違うコマがあると、推定の方が外れるため)。
    切り口のある側の縁を確かめられないまま、その側や反対側を推定した枠は、要確認にする
    """
    sides = ((left, right, -1, film, film_mid[0]), (right, left, 1, film[::-1], film_mid[1]))
    settled, inferred, doubts = [left, right], [], []

    def clear(e, sign, limit):  # 切り口に邪魔されずに測れている
        return e.source is EdgeSource.MEASURED and sign * (limit - e.mid) > C.END_BLUR

    for i, (e, other, sign, (limit, far_limit), mid_limit) in enumerate(sides):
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
            seen = (e.source is EdgeSource.MEASURED and e.score >= C.WEAK and abs(e.mid - expected) < C.END_NEAR)
            if sign * (mid_limit - expected) >= C.END_BLUR and not seen:
                # 傾いた切り口。最も内側の位置では近く見えても、中央では推定した位置まで縁が見えるはず
                doubts.append(END_HIDDEN)
    for e, far_limit in zip(settled, film[::-1]):  # もとにした縁が本物でなく、本物は切り口に隠れているかもしれない
        if e.source is EdgeSource.INFERRED and np.isfinite(far_limit):
            doubts.append(END_HIDDEN)
    return settled[0], settled[1], inferred, list(dict.fromkeys(doubts))


def _find_tb(strip: np.ndarray, u0: float, left: EdgeCurve, right: EdgeCurve, ways: list[RollValues],
             reach: float) -> tuple[EdgeCurve, EdgeCurve, bool]:
    """上下辺と、180度回して置かれたコマかどうか。向きは、位相と上下辺が合う方(同じなら多い方)

    上下辺は向きごとに違う範囲を探すが、向きを比べるときは、得点の高い方の測定値を両方に使う。
    向きごとの測定値で比べると、辺が見つからなかった向きの方が「ずれがない」ことになる
    """
    center = (left.mid + right.mid) / 2
    found = [refine_tb(strip, u0, left.mid, right.mid, w.top, w.bottom, reach) for w in ways]
    means = [trusted_mean(max(edges, key=lambda e: e.score)) for edges in zip(*found)]
    fits = [misfit(w, center, *means) for w in ways]
    turned = len(ways) > 1 and bool(fits[1] < fits[0])
    return *found[turned], turned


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
    ways = _ways(a, roll)
    if d.turned:
        ways.reverse()
    starts = [w.phi for w in ways if w.phi is not None] or [a.coarse_c]
    mid = (a.u0 + a.u1) / 2 if a.around is None else a.around
    found: list[float] = []
    for u in [p + k * C.PITCH for p in starts for k in range(-20, 21)] + [a.coarse_c]:
        # 重なるものは、先に挙げた方(そのコマの向き)だけを残す
        if abs(u - mid) <= _format(a).candidate_range and all(abs(u - x) >= C.PHASE_TOL for x in found):
            found.append(float(u))
    return sorted(found)
