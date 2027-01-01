"""穴のないフィルム(ブローニー、4x5)の、コマごとの処理の流れ(設計書4.12)。

135の pipeline.py の analyze と decide に当たる。135では座標(写像)が第1パスで決まるが、こちらは四角形が座標を
決めるので、判定(FrameDecision)ごとに座標(Placement)を持つ。使う側は、placed で解析結果に当てはめる。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..core.models import (
    Confidence,
    EdgeCurve,
    EdgeSource,
    FilmMap,
    FrameAnalysis,
    FrameBox,
    FrameDecision,
    FrameFormat,
    Placement,
)
from . import constants as C
from .loader import encoded_gray, focal_35mm, load_rgb
from .quad_finder import (
    SHEET,
    SIDES,
    STRIP,
    Found,
    _size,
    film_along,
    film_fill,
    finish,
    off_center,
    refine,
    shape_of,
    shrink,
    surroundings,
    to_ln,
)
from .quad_roll import Group, groups, is_auto, longer, second
from .quad_strip import first
from .render import valid_quad

log = logging.getLogger(__name__)

NO_QUAD = "コマの四辺を見つけられませんでした"
_MIDDLE = C.ROW_GAP / 2  # 座標の原点は、コマの中心が (0, ここ)。135と同じ未露光面の式(tone._terms)を使えるように

Quad = Sequence[tuple[float, float]]


# ---------------------------------------------------------------- 第1パス


def analyze(path: Path, fmt: FrameFormat) -> FrameAnalysis:
    """1枚の写真から、四角形の候補を挙げる。画像を読めなければ例外。候補がなければ error に入れる"""
    rgb = load_rgb(path)
    size = (rgb.shape[1], rgb.shape[0])
    focal = _focal_px(path, size)
    gray = encoded_gray(rgb)
    k = C.QUAD_PX / max(size)
    if k < 1:
        gray = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    a = FrameAnalysis(path.name, path, size, None, None, None, None, None, gray, None, None, None, format=fmt, focal=focal)
    small, k = shrink(gray)
    found = first(small, focal * _scale(a) * k, fmt.film)
    if not found:
        log.warning("%s 四角形の候補がない", path.name)
        return replace(a, error=NO_QUAD)
    best = found[0]
    place, box = _settle(a, _to_photo(best.quad, k * _scale(a)), best.curves, best.notes["along"])
    log.info("%s 焦点距離 %.0fpx 候補 %d 得点 %.2f 次点との差 %.2f", path.name, focal, len(found), best.total, best.margin)
    return replace(a, map=place.map, u0=place.u[0], u1=place.u[1], box0=box, found=tuple(found), place=place)


def _focal_px(path: Path, size: tuple[int, int]) -> float:
    """焦点距離 [px]。35mm判に換算した値の記録から決める。大まかでよい(15%違っても、縦横比はほとんど変わらない)"""
    mm = focal_35mm(path)
    if mm is None:
        log.warning("%s 焦点距離の記録がないので、%.0fmm とみなす", path.name, C.QUAD_FOCAL)
    return (mm or C.QUAD_FOCAL) / 43.27 * float(np.hypot(*size))


def _scale(a: FrameAnalysis) -> float:
    """四辺を探す画像(a.strip)の、元の写真に対する縮尺"""
    return a.strip.shape[1] / a.size[0]


def _to_photo(quad: np.ndarray, k: float) -> np.ndarray:
    """縮尺 k の画像の座標 → 元の写真の座標"""
    return (np.asarray(quad, float) + 0.5) / k - 0.5


def _from_photo(quad: Quad, k: float) -> np.ndarray:
    return (np.asarray(quad, float) + 0.5) * k - 0.5


# ---------------------------------------------------------------- 座標


def _aspect(quad: np.ndarray, focal: float, size) -> float:
    """横/縦。手で置いた四隅では、式で求められないことがある。そのときは、向かい合う辺の平均で決める"""
    r = float(shape_of(quad, focal, size)[0])
    if np.isfinite(r) and 0.2 < r < 5:
        return r
    side = np.hypot(*(np.roll(quad, -1, 0) - quad).T)  # 上、右、下、左
    return float((side[0] + side[2]) / (side[1] + side[3]))


def _settle(a: FrameAnalysis, quad: np.ndarray, curves: dict[str, tuple[float, float]], along: str,
            weak: EdgeSource = EdgeSource.PLACEHOLDER) -> tuple[Placement, FrameBox]:
    """四角形を、座標と枠にする。quad は元の写真の四隅。weak: 縁がはっきりしない辺の扱い"""
    aspect = _aspect(quad, a.focal, a.size)
    w, h = _size(aspect)
    left, top = -w / 2, _MIDDLE - h / 2
    corners = np.array([[left, top], [-left, top], [-left, top + h], [left, top + h]], np.float32)
    H = cv2.getPerspectiveTransform(corners, quad.astype(np.float32))
    u, v = (left - C.QUAD_MARGIN, -left + C.QUAD_MARGIN), (top - C.QUAD_MARGIN, top + h + C.QUAD_MARGIN)
    mm, rim = _real_size(aspect, along, a.format.film)
    area = float(cv2.contourArea(quad.astype(np.float32)))
    place = Placement(FilmMap(H, None, u), u, v, tuple((float(x), float(y)) for x, y in quad), float(np.sqrt(area / (w * h))), mm, rim)

    def edge(k: str, pos: float) -> EdgeCurve:
        bow, score = curves[k]
        return EdgeCurve(float(pos), 0.0, float(bow), float(score), EdgeSource.MEASURED if score >= C.STRONG else weak)

    return place, FrameBox(edge("L", left), edge("R", -left), edge("T", top), edge("B", top + h))


def _real_size(aspect: float, along: str, film: str) -> tuple[float, float]:
    """(1単位の実寸 [mm], 縁まで含めるときに広げる幅 [単位])。along は film_along の値"""
    ratio = longer(aspect)
    if film == SHEET:
        mm = C.SHEET_LONG / (C.QUAD_SHORT * ratio)
        return mm, C.SHEET_RIM / mm
    if along:
        across = _size(aspect)[1 if along == "LR" else 0]
    else:  # 6x4.5だけは、フィルムの幅方向が長辺になる
        across = C.QUAD_SHORT * (ratio if C.BROWNIE_645[0] < ratio < C.BROWNIE_645[1] else 1.0)
    mm = C.BROWNIE_ACROSS / across
    return mm, C.BROWNIE_RIM / mm


def placed(a: FrameAnalysis, d: FrameDecision | None) -> FrameAnalysis:
    """判定 d の座標に合わせた解析結果。送り穴のあるフィルムでは、a をそのまま返す"""
    if d is None or d.place is None:
        return a
    p = d.place
    return replace(a, map=p.map, u0=p.u[0], u1=p.u[1], place=p)


# ---------------------------------------------------------------- 第2パス


def compute_groups(items: Sequence[FrameAnalysis]) -> tuple[Group, ...]:
    """フォルダの縦横比の組。135のロール値に当たる"""
    known = tuple(groups([list(a.found) for a in items]))
    log.info("縦横比の組 %s", " ".join(f"{g.ratio:.3f}({g.n})" for g in known) or "なし")
    return known


def decide(a: FrameAnalysis, known: Sequence[Group], quad: Quad | None = None) -> FrameDecision:
    """枠の最終決定。quad は、手で置いた四隅(元の写真の座標)。あれば、ほかのコマは見ず、その近くの縁に合わせる"""
    if a.focal is None:
        return FrameDecision(None, Confidence.FAILED, (a.error,))
    if quad is not None:
        return _by_hand(a, quad)
    if not a.found:
        return FrameDecision(None, Confidence.FAILED, (NO_QUAD,))
    scale = _scale(a)
    small, k = shrink(a.strip)
    ranked = second(small, list(a.found), a.focal * scale * k, list(known), a.format.film)
    best = ranked[0]
    final = finish(a.strip, best, k, a.focal * scale, C.STRONG)
    if not np.isfinite(final.quad).all() or not np.isfinite(final.aspect):
        return FrameDecision(None, Confidence.FAILED, (NO_QUAD,))
    why = is_auto(final, best, list(known), a.strip.shape[::-1])
    place, box = _settle(a, _to_photo(final.quad, scale), final.curves, best.notes["along"])
    others = _others(ranked, _from_photo(final.quad, k), small.shape[::-1])
    log.info("%s 比 %.3f 次点との差 %.2f 得点 %s %s", a.frame_id, final.aspect, best.margin,
             " ".join(f"{s}{final.curves[s][1]:.2f}" for s in SIDES), " / ".join(why) or "自動")
    return FrameDecision(box, Confidence.REVIEW if why else Confidence.HIGH, tuple(why), place=place,
                         others=tuple(tuple((round(float(x), 1), round(float(y), 1)) for x, y in _to_photo(q, k * scale)) for q in others))


def _others(ranked: Sequence[Found], chosen: np.ndarray, size: tuple[int, int]) -> list[np.ndarray]:
    """選ばなかった四角形のうち、写真の中央を含み、互いにはっきり違うもの。得点の順"""
    near = C.QUAD_APART * min(size)
    kept = [chosen]
    for f in ranked:
        if len(kept) > C.QUAD_OTHERS:
            break
        if off_center(f.quad, size) == 0 and valid_quad(f.quad) and all(np.abs(f.quad - q).max() > near for q in kept):
            kept.append(f.quad)
    return kept[1:]


def _by_hand(a: FrameAnalysis, quad: Quad) -> FrameDecision:
    """手で置いた四隅の近くに、はっきりした縁があれば合わせる。ない辺は、置いた所のまま"""
    if not valid_quad(quad):
        return FrameDecision(None, Confidence.FAILED, ())
    scale, film = _scale(a), a.format.film
    q = _from_photo(quad, scale)
    got = refine(a.strip, q, a.focal * scale, reach=C.QUAD_SNAP, hold=C.STRONG)
    if min(score for _, score in got[1].values()) < C.STRONG:  # 強く反った辺かもしれない
        curled = refine(a.strip, q, a.focal * scale, reach=C.QUAD_SNAP, hold=C.STRONG, wide=True)
        if min(score for _, score in curled[1].values()) >= C.QUAD_SNAP_CURLED:
            got = curled
    if film == STRIP and np.isfinite(got[0]).all() and valid_quad(got[0]):
        # 弓が吸着の範囲を超える辺は、ほぼ直線のまま像に食い込む。縁の近くまで来たので、自動と同じ範囲で測り直す。
        # 4x5では、すぐ外の外形へ飛んで、正しい枠まで崩れる
        again = refine(a.strip, got[0], a.focal * scale, hold=C.STRONG)
        if all(again[1][k][1] >= got[1][k][1] - 1e-6 for k in SIDES):
            got = again
    found, curves = got[0], got[1]
    if not np.isfinite(found).all() or not valid_quad(found):  # つぶれた四角形では、縁を測れない
        found, curves = q, {k: (0.0, 0.0) for k in SIDES}
    small, k = shrink(a.strip)
    x, at = to_ln(small), _from_photo(found, k)
    aspect = _aspect(at, a.focal * scale * k, small.shape[::-1])
    along = film_along(film_fill(x, at, aspect, surroundings(x, at, aspect)["level"]), film)
    place, box = _settle(a, _to_photo(found, scale), curves, along, EdgeSource.MANUAL)
    log.info("%s 手で置いた四隅 比 %.3f 得点 %s", a.frame_id, aspect, " ".join(f"{s}{curves[s][1]:.2f}" for s in SIDES))
    return FrameDecision(box, Confidence.HIGH, (), place=place)
