"""ブローニー: フィルムの両端から、コマの四角形の候補を作る(設計書4.12)。

像が薄くて見えない辺があると、四辺の組み合わせ(quad_finder)では候補に挙がらない。フィルムの端は、像の濃さによらず、
素抜けと外の光の境としてはっきり写る。画面の幅がフィルムの幅に占める割合は、1本の中でほぼ一定なので、両端が見えれば、
幅方向の2辺の位置が決まる。残りは、長手方向のどこにコマがあるかだけになる
"""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .frame_finder import _step, _vote
from . import quad_finder
from .quad_finder import CLOSE, CUT, FILL, SHORT, SIDES, SLOPES, STRIP, Found, Lines, _homography, measure, off_center, ranked, rate, to_ln

FILM_PX = 336  # フィルムの端を探す縮小画像の長辺
LIGHT_DROP = 0.3  # 外の光とみなす、最も明るい所からの暗さの上限(対数)。これより暗い所は切りそろえ、コマの縁が見えないようにする
EDGE_STEP = 0.08  # 外の光と素抜けの差の下限
NOT_FILM = 1.3  # 外の光よりこれ以上暗い所は、フィルムの縁でない(ライトボックスの外、黒い枠、物差し)
BORDER = 8  # 写真の縁の近くの線も探せるように、縁の画素を外へ延ばす幅
EDGE_REACH = 6  # 直線からの、端の弓なりを測る範囲 [縮小画像の画素]
EDGE_SHARE = (0.7, 0.4)  # 端が見える割合の下限。(フィルムのある範囲の中で, 写真全体に対して)
PARALLEL = 0.08  # 両端の傾きの差の上限
NARROWEST = 0.3  # 両端の間隔の下限。写真の短辺に対する比
BANDS = 2  # 1枚で使う、両端の組の数
PLACES = 4  # 1組の両端と縦横比ごとに試す、長手方向の位置の数
LEAN = np.arange(-0.75, 0.76, 0.25)  # 長手方向の2辺の傾き。辺の端での、中央からのずれ [単位]
STRETCH = 0.05  # 長手方向の長さの、縦横比からの外れ。幅方向の傾きを決めていないので、実物で5%違うことがある

RATIOS = (41.5 / 56, 1.0, 69.5 / 56, 76 / 56, 84 / 56, 2.0)  # 長手/幅。フォルダの値が決まる前に使う目安
ON_END = 0.02  # 辺がフィルムの端に乗っているとみなす距離。帯の幅に対する比
FOG = (0.3, 0.6)  # 縁のかぶり。(端の近くが、コマの近くより暗い量 [対数], そう見える長さの割合)
FOGGED = 12  # かぶった縁があるとき、内側の縁に合わせ直す候補の数


class Band(NamedTuple):
    """写真に写ったフィルムの帯。H は (長手方向, 幅方向) → 画素。幅方向は、両端の直線が ±0.5"""

    H: np.ndarray
    ends: tuple[np.ndarray, np.ndarray]  # 両端の、長手方向の位置 → 幅方向の位置の2次式。反りで弓なりになるため
    along: str  # フィルムの長手方向。"LR"=写真の横、"TB"=縦
    score: float
    fog: str = ""  # 光線漏れで黒くかぶっている側。L R T B


def _edges(y: np.ndarray, side: int, light: float) -> list[tuple[float, float, float]]:
    """縦に近い、フィルムの端。(得点, 傾き, x0)。side は 0=左の端、1=右の端"""
    y = cv2.copyMakeBorder(y, 0, 0, BORDER, BORDER, cv2.BORDER_REPLICATE)
    L = Lines(np.maximum(y, light - LIGHT_DROP))
    rows, sign, out = np.arange(2, L.h - 2, 2), (-1 if side == 0 else 1), []
    for s, x0 in zip(*L.best(side)):
        c = x0 + SLOPES[s] * (rows - L.yc)
        ok = (c > BORDER) & (c < L.w - 1 - BORDER)
        if ok.mean() < 0.6:
            continue
        r, c = rows[ok], np.round(c[ok]).astype(int)
        o = np.median([y[r, c + sign * k] for k in (2, 3, 4)], 0)
        i = np.median([y[r, c - sign * k] for k in (3, 4, 5)], 0)
        good = (o - i > EDGE_STEP) & (o > light - LIGHT_DROP)
        film = good | (i < light - EDGE_STEP) & (i > light - NOT_FILM)  # 中も外も光なら、フィルムがそこまで来ていない
        if good.sum() > EDGE_SHARE[0] * film.sum() and good.mean() > EDGE_SHARE[1]:
            out.append((float(good.sum() / film.sum()), float(SLOPES[s]), float(x0) - BORDER))
    return out


def _plane(p: np.ndarray, q: np.ndarray, f: float, c: np.ndarray) -> np.ndarray | None:
    """平行な2本の線の像から、帯の面を復元する。p と q は、それぞれ線の上の2点 [px]。

    幅方向の傾きだけは2本の線では決まらないので、真上から撮ったとみなす。残る誤差は、四辺を測るときに吸収する
    """
    a, b = (np.cross(*np.column_stack([(z - c) / f, np.ones(2)])) for z in (p, q))
    d = np.cross(a, b)
    if np.linalg.norm(d) < 1e-12:
        return None
    d /= np.linalg.norm(d)
    n = np.array([0, 0, 1.0]) - d[2] * d
    n /= np.linalg.norm(n)
    w = np.cross(n, d)
    v0, v1 = -(a @ n) / (a @ w), -(b @ n) / (b @ w)
    M = np.column_stack([d * (v1 - v0), w * (v1 - v0), n + w * (v0 + v1) / 2])  # 帯の座標 → 視線
    return np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]]) @ M


def bands(x: np.ndarray, f: float) -> list[Band]:
    """フィルムの両端が見える帯。x は縮小画像の対数、f はその焦点距離。

    狙いのコマは写真の中央を含むので、中央を含まない帯(横に置いた物差しなど)は数えない
    """
    r = FILM_PX / max(x.shape)
    small = cv2.resize(x, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    light = float(np.percentile(small, 99))
    c = np.array([(x.shape[1] - 1) / 2, (x.shape[0] - 1) / 2])
    found = []
    for along, y in (("LR", small.T), ("TB", small)):
        mid, at = (len(y) - 1) / 2, np.array([0.0, len(y) - 1.0])
        ends = [_edges(y, side, light) for side in (0, 1)]
        for a in ends[0]:
            for b in ends[1]:
                if b[2] - a[2] > NARROWEST * min(small.shape) and abs(a[1] - b[1]) < PARALLEL:
                    lines = [np.column_stack([s * (at - mid) + x0, at]) for _, s, x0 in (a, b)]
                    found.append((a[0] + b[0], along, b[2] - a[2], a[2], [(z[:, ::-1] if along == "LR" else z) for z in lines]))
    found.sort(key=lambda z: -z[0])
    out, kept = [], []
    for score, along, width, left, lines in found:
        if any(along == k[0] and abs(left - k[1]) < 0.06 * width and abs(left + width - k[1] - k[2]) < 0.06 * width for k in kept):
            continue
        H = _plane(*((z + 0.5) / r - 0.5 for z in lines), f, c)
        if H is not None and abs(cv2.perspectiveTransform(c[None, None], np.linalg.inv(H))[0, 0, 1]) < 0.5:
            kept.append((along, left, width))
            b = Band(H, tuple(_bowed(x, H, v, light, EDGE_REACH / width) for v in (-0.5, 0.5)), along, score)
            out.append(b._replace(fog=_fogged(x, b)))
            if len(out) == BANDS:
                break
    return out


def _span(H: np.ndarray, size) -> tuple[float, float]:
    """写真に写っている、長手方向の範囲"""
    corner = np.array([[[0, 0], [size[0] - 1, 0], [size[0] - 1, size[1] - 1], [0, size[1] - 1]]], float)
    u = cv2.perspectiveTransform(corner, np.linalg.inv(H))[0, :, 0]
    return float(u.min()), float(u.max())


def _bowed(x: np.ndarray, H: np.ndarray, at: float, light: float, reach: float) -> np.ndarray:
    """直線で見つけた端 at の近くで、光との境を測り、2次式にする"""
    line = np.array([0.0, 0.0, at])
    u0, u1 = _span(H, x.shape[::-1])
    if not np.isfinite([u0, u1]).all() or u1 - u0 > 20:
        return line
    u, d = np.linspace(u0, u1, 80), np.linspace(-reach, reach, 49)
    sign = 1 if at > 0 else -1
    U, D = np.meshgrid(u, d, indexing="ij")
    q = cv2.perspectiveTransform(np.stack([U.ravel(), at + sign * D.ravel()], 1)[None], H)[0].astype(np.float32).reshape(*U.shape, 2)
    p = cv2.remap(x, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    step = _step(np.nan_to_num(p, nan=-9).astype(np.float32), 4, 1)  # 内から外へ
    j = np.argmax(step, 1)
    film = p[:, :18].max(1) > light - NOT_FILM  # 内側のどこかに素抜けが見えること。端の近くは、かぶって黒いことがある
    ok = np.isfinite(p).all(1) & (step.max(1) > EDGE_STEP) & (p.max(1) > light - LIGHT_DROP) & film
    for _ in range(3):
        if ok.sum() < 20:
            return line
        c = np.polyfit(u[ok], at + sign * d[j[ok]], 2)
        off = np.abs(np.polyval(c, u) - at - sign * d[j])
        ok &= off < max(3 * float(np.median(off[ok])), reach / 24)
    return c


def across(band: Band, s: float, k: int, fill: float) -> float:
    """長手方向の位置 s での、コマの縁の幅方向の位置。k は 0=手前の辺、1=奥の辺。コマはフィルムの幅の中央にあるとみなす"""
    v0, v1 = (np.polyval(e, s) for e in band.ends)
    return float(v0 + (v1 - v0) * (1 + (fill if k else -fill)) / 2)


def stretched(quad: np.ndarray, band: Band, fill: float, ratios: tuple[float, ...]) -> np.ndarray | None:
    """フィルムを横切る2辺はそのままに、残りの2辺を、フィルムの両端から決めた位置へ移す。

    像が薄い側の縁が見えず、中の線に合わせた四角形を直す。できた形が、どの縦横比とも大きく違えば None
    """
    q = cv2.perspectiveTransform(quad[None].astype(float), np.linalg.inv(band.H))[0]
    q = q[np.argsort(np.arctan2(*(q - q.mean(0)).T[::-1]))]  # (-,-) (+,-) (+,+) (-,+) の順
    out = np.empty((4, 2))
    for near, far in ((0, 3), (1, 2)):
        a, b = q[near], q[far]
        if b[1] - a[1] < 0.1:
            return None
        for i, k in ((near, 0), (far, 1)):
            s = a[0]
            for _ in range(3):
                v = across(band, s, k, fill)
                s = a[0] + (b[0] - a[0]) * (v - a[1]) / (b[1] - a[1])
            out[i] = s, v
    long = (out[1, 0] + out[2, 0] - out[0, 0] - out[3, 0]) / (out[2, 1] + out[3, 1] - out[0, 1] - out[1, 1])
    if min(abs(long / r - 1) for r in ratios) > 2 * STRETCH:
        return None
    return _ordered(cv2.perspectiveTransform(out[None], band.H)[0])


def _ordered(q: np.ndarray) -> np.ndarray:
    """四隅を、写真の上での 左上 右上 右下 左下 の順に"""
    q = q[np.argsort(np.arctan2(*(q - q.mean(0)).T[::-1]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def proposals(x: np.ndarray, band: Band, fill: float, ratio: float) -> list[np.ndarray]:
    """帯の中の、コマの四角形の候補。fill は画面の幅/フィルムの幅、ratio は画面の長手/幅"""
    size = x.shape[::-1]
    long = fill * ratio  # フィルムの幅を1とした長さ
    S = 16 * SHORT / (fill * min(1.0, ratio))  # 1単位を16画素で見る
    u0, u1 = _span(band.H, size)
    if not np.isfinite([u0, u1]).all() or u1 - u0 > 20:
        return []
    n = int((u1 - u0) * S)
    M = band.H @ np.array([[1 / S, 0, u0], [0, 0.9 * fill / 64, -0.45 * fill], [0, 0, 1]])
    p = cv2.warpPerspective(x, M, (n, 64), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    step = _step(p.reshape(32, 2, n).mean(1), 3, 1)
    lean = np.round(LEAN[:, None] * np.linspace(-1, 1, 32) * 16).astype(int)
    first, last = (np.max([np.mean([np.roll(r, -k) for r, k in zip(v, q)], 0) for q in lean], 0)
                   for v in (cv2.dilate(_vote(z).astype(np.float32), np.ones((1, 5), np.uint8)) for z in (-step, step)))
    lengths, out = np.unique(np.round(long * S * np.linspace(1 - STRETCH, 1 + STRETCH, 11)).astype(int)), []
    if lengths[-1] >= n:
        return []
    each = np.array([first[:n - lengths[-1]] + last[d:d + n - lengths[-1]] for d in lengths])
    both, pick = each.max(0), lengths[each.argmax(0)]
    for i in np.argsort(-both):
        if any(abs(i - j) < 14 for j, _ in out):
            continue
        a, b = u0 + i / S, u0 + (i + pick[i]) / S
        q = _ordered(cv2.perspectiveTransform(np.array([[(s, across(band, s, k, fill)) for s, k in ((a, 0), (b, 0), (b, 1), (a, 1))]]), band.H)[0])
        if off_center(q, size) == 0 and q.min() > -4 and (q < np.array(size) + 4).all():
            out.append((i, q))
            if len(out) == PLACES:
                break
    return [q for _, q in out]


def share(quad: np.ndarray, band: Band) -> tuple[str, float]:
    """四角形の幅が、帯の幅に占める割合。(幅方向の2辺 "LR" か "TB", 割合)"""
    mid = cv2.perspectiveTransform(((quad + np.roll(quad, -1, 0)) / 2)[None], np.linalg.inv(band.H))[0]  # 上 右 下 左 の辺の中央
    return ("TB", float(abs(mid[2, 1] - mid[0, 1]))) if band.along == "LR" else ("LR", float(abs(mid[1, 1] - mid[3, 1])))


def follow(start: np.ndarray, quad: np.ndarray, edges: dict[str, float], hold: float) -> np.ndarray | None:
    """向かい合う2辺の一方だけが見えたとき、見えない方を、見えた方と同じだけ動かす。幅は変わらないため"""
    H = _homography(start, 1, 1)
    q = cv2.perspectiveTransform(quad[None].astype(float), np.linalg.inv(H))[0]
    moved = False
    for a, b, ax, ia, ib in (("L", "R", 0, (0, 3), (1, 2)), ("T", "B", 1, (0, 1), (3, 2))):
        if (edges[a] < hold) == (edges[b] < hold):
            continue
        seen, lost = ((ib, 1.0), ia) if edges[a] < hold else ((ia, 0.0), ib)
        q[list(lost), ax] += q[list(seen[0]), ax].mean() - seen[1]
        moved = True
    return cv2.perspectiveTransform(q[None], H)[0] if moved else None


# ---------------------------------------------------------------- 光線漏れで黒くかぶった縁


def _fogged(x: np.ndarray, band: Band) -> str:
    """かぶっている側。端のすぐ内側が黒く、コマに近づくほど素抜けの明るさに戻る。

    コマの縁をフィルムの端と取り違えた帯(黒い枠)では、端の内側は像なので、この形が長く続くことはまずない
    """
    u0, u1 = _span(band.H, x.shape[::-1])
    if not np.isfinite([u0, u1]).all() or u1 - u0 > 20:
        return ""
    u, rim, out = np.linspace(u0, u1, 120), (1 - FILL[STRIP]) / 2, ""
    for k, name in enumerate("TB" if band.along == "LR" else "LR"):
        v0, v1 = (np.polyval(e, u) for e in band.ends)
        end, way = (v0, v1 - v0) if k == 0 else (v1, v0 - v1)
        p = []
        for part in ((0.12, 0.2, 0.28), (0.6, 0.7, 0.8)):
            uv = np.stack([np.tile(u, 3), np.concatenate([end + way * rim * r for r in part])], 1)
            q = cv2.perspectiveTransform(uv[None], band.H)[0].astype(np.float32)
            p.append(cv2.remap(x, q[:, :1], q[:, 1:], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan).reshape(3, -1).mean(0))
        seen = np.isfinite(p[0]) & np.isfinite(p[1])
        if seen.sum() > 20 and np.mean((p[1] - p[0])[seen] > FOG[0]) > FOG[1]:
            out += name
    return out


def _depth(quad: np.ndarray, band: Band, side: str) -> float:
    """四角形の辺が、フィルムの端からどれだけ内側か。帯の幅に対する比"""
    i = SIDES.index(side)
    mid = quad[[[0, 3], [1, 2], [0, 1], [3, 2]][i]].mean(0)
    u, v = cv2.perspectiveTransform(mid[None, None].astype(float), np.linalg.inv(band.H))[0, 0]
    v0, v1 = (np.polyval(e, u) for e in band.ends)
    return float((v - v0 if side in "LT" else v1 - v) / (v1 - v0))


def allow_fog(a: Found, strips: list[Band]) -> None:
    """かぶった縁に合わせて、得点を直す。端に乗った辺は減点し、コマの縁に合う辺では、かぶりのむらを減点しない"""
    strips = [b for b in strips if b.fog]
    if not strips or "fog" in a.notes:
        return
    # 片方の端を、横の物差しなどと取り違えた帯もある。四角形の幅が、コマの縁か、フィルムの端に合う帯で見る
    band = min(strips, key=lambda b: min(abs(share(a.quad, b)[1] - r) for r in (FILL[STRIP], 1.0)))
    n = dict(a.notes, fog="", on_end="")
    before = rate(n)
    n["rough"], n["level"], n["beyond"] = dict(n["rough"]), dict(n["level"]), list(n["beyond"])
    rim, across_film = (1 - FILL[STRIP]) / 2, "TB" if band.along == "LR" else "LR"
    for k in band.fog:
        d = _depth(a.quad, band, k)
        if abs(d) < ON_END:
            n["on_end"] += k
        elif abs(d - rim) < ON_END:
            n["fog"] += k
            n["rough"][k] = 0.0
            # 長手方向の2辺を、かぶった側の角の先へ延ばした所
            for j in (SIDES.index(s) for s in SIDES if s not in across_film):
                n["beyond"][2 * j + (k in "RB")] = 0.0
    if n["fog"]:  # かぶった側の外の明るさは、素抜けの明るさではない
        level = [n["level"][k] for k in SIDES if k not in n["fog"]]
        n["uneven"] = float(max(level) - min(level))
    a.total += rate(n) - before - CUT * len(n["on_end"])
    a.notes = n


def first(small: np.ndarray, f: float, film: str | None = None) -> list[Found]:
    """第1段。quad_finder.first の候補に、かぶった縁の内側へ合わせ直したものを足す"""
    found = quad_finder.first(small, f, film)
    if film != STRIP or not found:
        return found
    x = to_ln(small)
    strips = [b for b in bands(x, f) if b.fog]
    if not strips:
        return found
    more = []
    for b in strips:
        for a in found[:FOGGED]:
            q = stretched(a.quad, b, FILL[STRIP], RATIOS)
            if q is not None and (m := measure(x, q, f, film, CLOSE)) is not None:
                more.append(m)
    found = found + more
    for a in found:
        allow_fog(a, strips)
    return ranked(found, min(x.shape))
