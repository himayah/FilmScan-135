"""穴のないフィルム: フォルダの縦横比の組を使って、四角形を選び直す(設計書4.12)。"""

from __future__ import annotations

import copy
from typing import NamedTuple

import cv2
import numpy as np

from . import constants as C
from .quad_finder import (
    CLOSE,
    FILL,
    FILL_COST,
    STRIP,
    Found,
    _homography,
    _size,
    film_along,
    measure,
    misfit,
    off_center,
    ranked,
    shape_of,
    to_ln,
)
from .quad_strip import Band, allow_fog, bands, follow, proposals, share, stretched

# 自動で通さない理由。画面では、利用者向けの文言に置き換える(GUI設計書5.4)
WEAK_EDGE, CLOSE_SECOND, NO_MATCH, LINE_GOES_ON = "弱い辺", "次点と近い", "縦横比", "角の先に縁"
TWO_FRAMES, BAD_WIDTH, FILM_OUTLINE, AT_CUT = "2コマかもしれない", "フィルムの幅と合わない", "フィルムの外形かもしれない", "切り口かもしれない"
UNEVEN, BENT_EDGE, OFF_CENTER, SKEWED = "外の明るさが辺で違う", "弓なりがそろわない", "写真の中央を含まない", "直角でない"

NEAR = 0.012  # 縦横比が組と合うとみなす幅。復元の誤差は95%点で0.8%
BONUS = 1.0
FILL_NEAR = 0.012  # 画面の幅/フィルムの幅が、フォルダの値と合うとみなす幅(標準偏差)。実物の2本では、1本の中で±0.5〜1.5%
BENT = 0.27  # 向かい合う辺の弓の、反りの形からの外れの上限。中央のコマの1辺だけなら、弓0.38まで通る。0.2まで下げると、135の正しいコマも止まる
CURLED = (6, 3, 0.5)  # 強く反った辺も探して測り直す、(上位の候補の数, 測り直す回数, 求める四辺の得点)
WHOLE = 0.97  # 四角形の幅が帯の幅のこれより多くを占めれば、同じものとみなす。本当のフィルムなら0.91前後
BASIS = (2.2, 0.35, 0.3)  # 組を作るのに使うコマの、得点 / 次点との差 / 最も弱い辺


class Group(NamedTuple):
    """縦横比の近いコマの組"""

    ratio: float  # 長辺/短辺の中央値
    n: int
    along: tuple[float, ...] = ()  # フィルムの向きが分かるコマの、長手/幅の中央値。6x4.5と6x8は、長辺/短辺では同じ組になる
    fill: float = FILL[STRIP]  # 画面の幅/フィルムの幅の中央値。カメラによって少し違う


def longer(a: float) -> float:
    return max(a, 1 / a)


def _along(a: Found, aspect: float) -> float | None:
    """フィルムの長手/幅。向きが分からなければ None"""
    way = a.notes["along"]
    return None if not way else aspect if way == "LR" else 1 / aspect


def off_group(a: Found, aspect: float, g: Group) -> float:
    """縦横比 aspect の、組からの外れの割合。a は、フィルムの向きを調べた四角形。

    向きが分かれば、長手/幅で比べる。長辺/短辺では、1に近い比(6x6)のコマの辺が内側へずれて、長短が入れ替わっても気づけない
    """
    r = _along(a, aspect)
    if r is not None and g.along:
        return min(abs(r / x - 1) for x in g.along)
    return abs(longer(aspect) / g.ratio - 1)


def groups(firsts: list[list[Found]]) -> list[Group]:
    """四辺がはっきりしたコマの、縦横比の組。2コマ以上のものだけ"""
    use = [c[0] for c in firsts
           if c and c[0].total > BASIS[0] and c[0].margin > BASIS[1] and min(c[0].notes["edges"]) > BASIS[2]]
    sided = [r for a in use if (r := _along(a, a.aspect)) is not None]
    along = [r for r, _ in _clusters(sided)]
    out = [Group(r, n, tuple(x for x in along if abs(longer(x) / r - 1) < 2 * NEAR), _fill_of(use, r))
           for r, n in _clusters([longer(a.aspect) for a in use])]
    # 1〜2コマだけの組は、たまたま比の近い誤りのことがある。多い組の1割に満たないものは使わない
    return [g for g in out if g.n >= max(2, 0.1 * out[0].n)]


def _fill_of(use: list[Found], ratio: float) -> float:
    """組の、画面の幅/フィルムの幅。フィルムの向きが分かったコマだけで見る"""
    seen = [r for a in use if a.notes["along"] and abs(longer(a.aspect) / ratio - 1) < 2 * NEAR for r in a.notes["fill"].values()]
    return float(np.median(seen)) if len(seen) >= 2 else FILL[STRIP]


def _clusters(values: list[float]) -> list[tuple[float, int]]:
    """値の近いものの集まり。(中央値, 個数)。多い順で、2つ以上のものだけ"""
    out = []
    left = np.array(sorted(values))
    while len(left):  # 近くに最も多く集まる所から取る
        n = [(np.abs(left / a - 1) < NEAR).sum() for a in left]
        near = np.abs(left / left[int(np.argmax(n))] - 1) < NEAR
        if near.sum() < 2:
            break
        out.append((float(np.median(left[near])), int(near.sum())))
        left = left[np.abs(left / out[-1][0] - 1) > 2 * NEAR]
    return out


def _line(p, q):
    return np.cross([*p, 1.0], [*q, 1.0])


def predict(quad: np.ndarray, side: int, aspect: float, f: float, size) -> np.ndarray | None:
    """side(0=右 1=下 2=左 3=上)を隠し、残り3辺と焦点距離と縦横比(横/縦)から決める"""
    P = np.roll(quad, -side, 0)  # 隠す辺が、P[1]〜P[2] になる
    want = aspect if side % 2 == 0 else 1 / aspect
    c = np.array([(size[0] - 1) / 2, (size[1] - 1) / 2])
    P = (P - c) / f
    top, left, bottom = _line(P[0], P[1]), _line(P[0], P[3]), _line(P[3], P[2])
    far = np.cross(top, bottom)  # 奥行きの向き。隠した辺は、これと直角な向きの消失点を通る
    v = np.cross(left, far)

    def quad_at(s):
        a = P[0] + s * (P[1] - P[0])
        b = np.cross(np.cross([*a, 1.0], v), bottom)
        return np.array([P[0], a, b[:2] / b[2], P[3]]) if abs(b[2]) > 1e-12 else None

    s = 1.0
    for _ in range(8):  # 比は s にほぼ比例する
        q = quad_at(s)
        if q is None:
            return None
        r = float(shape_of(q, 1.0, (1, 1))[0])
        if not np.isfinite(r) or r <= 0:
            return None
        s *= np.clip(want / r, 0.3, 3)
        if not 0.2 < s < 4:
            return None
    return np.roll(quad_at(s) * f + c, side, 0)


def second(small: np.ndarray, found: list[Found], f: float, known: list[Group], film: str | None = None) -> list[Found]:
    """組の縦横比に合う四角形を足し、合うものに加点して選び直す"""
    if not found or not known:
        return found
    x = to_ln(small)
    size = x.shape[::-1]
    pool = [copy.copy(a) for a in found]
    tried = [a.quad for a in pool]
    for a in found[:6]:
        for g in known:
            for asp in (g.ratio, 1 / g.ratio):
                for side in range(4):
                    q = predict(a.quad, side, asp, f, size)
                    if q is None or q.min() < -4 or (q > np.array(size) + 4).any():
                        continue
                    if any(np.abs(q - t).max() < 0.008 * min(size) for t in tried):
                        continue
                    tried.append(q)
                    m = measure(x, q, f, film, CLOSE)
                    if m is not None:
                        pool.append(m)
    strips = [b for b in bands(x, f) if not _is_frame(b, found)] if film == STRIP else []
    for b in strips:
        pool += _from_film(x, b, f, known, [a.quad for a in found[:12]], tried)
    _favor(pool, strips, known, film)
    if film == STRIP:
        more = _curled(x, sorted(pool, key=lambda a: -a.total)[:CURLED[0]], f, known)
        _favor(more, strips, known, film)
        pool += more
    return ranked(pool, min(size))


def _favor(pool: list[Found], strips: list[Band], known: list[Group], film: str | None) -> None:
    """フォルダの値と合う四角形に加点する"""
    for a in pool:
        allow_fog(a, strips)
        _by_film(a, strips, film)
        off = min(off_group(a, a.aspect, g) for g in known)
        a.notes = dict(a.notes, off=off, alone=a.total)
        if not a.notes.get("assumed"):
            a.total += BONUS * float(np.exp(-0.5 * (off / (NEAR / 2)) ** 2))
        if a.notes["along"]:  # フィルムの幅に占める割合も、フォルダの値と合えば加点する
            r = next(iter(a.notes["fill"].values()))
            a.total += BONUS * float(np.exp(-0.5 * (min(abs(r / g.fill - 1) for g in known) / FILL_NEAR) ** 2))


def _curled(x: np.ndarray, pool: list[Found], f: float, known: list[Group]) -> list[Found]:
    """強く反った辺も探して測り直したもの。弓を広く探すと像の中の線にも合うので、四辺ともはっきりして、縦横比も合うものだけ"""
    out = []
    for a in pool:
        for _ in range(CURLED[1]):  # 1回では縁まで届かないことがある
            a = measure(x, a.quad, f, STRIP, wide=True)
            if a is None:
                break
        if a is not None and min(a.notes["edges"]) >= CURLED[2] and min(off_group(a, a.aspect, g) for g in known) < 2 * NEAR:
            out.append(a)
    return out


def _is_frame(band: Band, found: list[Found]) -> bool:
    """帯が、フィルムでなくコマそのものか。黒い枠で外の光が隠れていると、素抜けを光と見て、コマの縁を拾う。

    かぶった帯を除くのは念のため。四角形がフィルムの端に乗っても、帯を捨てないようにする(今ある写真では、結果は変わらない)
    """
    return not band.fog and any(min(a.notes["edges"]) >= 0.5 and share(a.quad, band)[1] > WHOLE for a in found[:3])


def _from_film(x: np.ndarray, band: Band, f: float, known: list[Group], seen: list[np.ndarray], tried: list[np.ndarray]) -> list[Found]:
    """フィルムの両端から決めた四角形。見えない辺は、両端から決めた所に置いたままにする"""
    out, size = [], x.shape[::-1]
    ends = "LR" if band.along == "LR" else "TB"  # 長手方向の位置を決める2辺
    for g in known:
        ratios = tuple(dict.fromkeys(g.along or (g.ratio, 1 / g.ratio)))
        quads = [q for r in ratios for q in proposals(x, band, g.fill, r)]
        for q in quads + [q for s in seen if (q := stretched(s, band, g.fill, ratios)) is not None]:
            if any(np.abs(q - t).max() < 0.008 * min(size) for t in tried):
                continue
            tried.append(q)
            m = measure(x, q, f, STRIP, CLOSE, C.STRONG)
            if m is None:
                continue
            # 片方でも見えなければ、長さは縦横比から仮定したもの。縦横比が合うことは、根拠にならない
            m.notes["assumed"] = min(m.curves[k][1] for k in ends) < C.STRONG
            out.append(m)
            moved = follow(q, m.quad, {k: c[1] for k, c in m.curves.items()}, C.STRONG)
            if moved is not None and (m := measure(x, moved, f, STRIP, CLOSE, C.STRONG)) is not None:
                m.notes["assumed"] = min(m.curves[k][1] for k in ends) < C.STRONG
                out.append(m)
    return out


def _by_film(a: Found, strips: list[Band], film: str | None) -> None:
    """辺の近くにフィルムの端が見えない四角形に、写真全体から見つけた両端との比べを足す。

    帯の幅いっぱいなら、帯がフィルムでなくコマの縁かもしれないので、何も足さない
    """
    if a.notes["fill"] or not strips:
        return
    k, r = share(a.quad, strips[0])
    if r > WHOLE:
        return
    n = dict(a.notes, fill={k: r}, borrowed=True)
    n["misfit"], n["along"] = misfit(n["fill"], film), film_along(n["fill"], film)
    a.total -= FILL_COST * (n["misfit"] - a.notes["misfit"])
    a.notes = n


def bent(a: Found, size) -> float:
    """向かい合う辺の弓が、フィルムの反りの形からどれだけ外れているか。

    反りによる弓は、写真の中心からの向きつきの距離にほぼ比例する。中心をはさむ2辺なら逆向き、コマが中心から外れていれば
    同じ向きになる。1辺だけが弓なりなら、像の中の線に乗っている。弓の大きさそのものは見ない(135の実写では、正しい辺でも
    探す範囲の端まで曲がる)
    """
    w, h = _size(a.aspect)
    u, v = cv2.perspectiveTransform(np.array([[[(size[0] - 1) / 2, (size[1] - 1) / 2]]], float), np.linalg.inv(_homography(a.quad, w, h)))[0, 0]
    b = {k: a.curves[k][0] for k in "LRTB"}
    return float(max(abs(b[p] * y - b[q] * x) / np.hypot(x, y) for p, q, x, y in (("L", "R", -u, w - u), ("T", "B", -v, h - v))))


def is_auto(final: Found, picked: Found, known: list[Group], size) -> list[str]:
    """自動で通してよいか。空ならよい。picked は縮小画像で選んだときの結果、size は元の写真の (幅, 高さ)"""
    n, why = picked.notes, []
    if min(final.curves[k][1] for k in "LRTB") < 0.30:
        why.append(WEAK_EDGE)
    if picked.margin < 0.5:
        why.append(CLOSE_SECOND)
    alone = not known or min(off_group(picked, final.aspect, g) for g in known) > NEAR
    # 1本に1コマだけのサイズ。比べる相手の代わりに、フィルムの幅と合い、四辺が強く、次点と離れていることを求める。
    # 裏付けは picked のものなので、仕上げで形が変わっていれば使えない。2コマ分でもフィルムの幅とは合うので、そこは厳しく見る。
    # 写真全体から借りた両端(borrowed)は数えない。四角形のすぐ外を見ていないので、コマの半分でも幅は合ってしまう
    same = abs(longer(final.aspect) / longer(picked.aspect) - 1) < NEAR
    fits = n["fill"] and not n.get("borrowed") and not n.get("fog") and n["misfit"] == 0
    backed = same and fits and n["split"] < 0.5 and min(n["edges"]) >= 0.5 and picked.margin >= 1.0 and sum(n["beyond"]) < 1.0
    if alone and not backed:
        why.append(NO_MATCH)
    if sum(n["beyond"]) > 1.5:
        why.append(LINE_GOES_ON)
    if n["split"] > 0.75:
        why.append(TWO_FRAMES)
    if n["misfit"] > 0.5:
        why.append(BAD_WIDTH)
    if n["unbounded"]:
        why.append(FILM_OUTLINE)
    if n["cut"] or final.notes["cut"] or n.get("on_end"):  # on_end は念のため。今ある写真では、ほかの理由でも止まる
        why.append(AT_CUT)
    if n["uneven"] > 0.25:
        why.append(UNEVEN)
    if bent(final, size) > BENT:
        why.append(BENT_EDGE)
    if off_center(final.quad, size) > 0:
        why.append(OFF_CENTER)
    if abs(final.skew) > 2:
        why.append(SKEWED)
    return why
