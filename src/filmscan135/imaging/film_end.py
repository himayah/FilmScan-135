"""フィルムの切り口(設計書4.3)。短冊の端のコマで、切り口をコマの縁と間違えないようにする。

切り口の外は透過光だけなので、送り穴の中と同じ明るさになる。縁の検出は「外の方が明るい」ことを
手がかりにするので、切り口は満点の縁に見えてしまう。帯の、切り口より外を塗りつぶして段差をなくす。
計算の手順と値は参照実装の film_ends と同じ。変えるときは設計書と参照実装も合わせること。
"""

from __future__ import annotations

import numpy as np

from . import constants as C
from .strip import V0

_S = C.STRIP_PPM
WHOLE = (-np.inf, np.inf)  # 切り口が写っていない
Range = tuple[float, float]


def cover_film_ends(strip: np.ndarray, u0: float, visible: Range) -> tuple[np.ndarray, Range, Range]:
    """切り口より外を、すぐ内側の明るさで塗りつぶした帯と、フィルムのある長手方向の範囲 [mm] を2通り。

    1つ目の範囲の端は、コマの高さの中で最も内側に来る切り口の位置。2つ目は、コマの高さの中央での位置
    (切り口が傾いていると、この2つは違う)。切り口が写っていない側は ±inf で、両側ともなければ帯をそのまま返す。
    """
    return _cover(strip, u0, visible, rebate=False)[:3]


def cover_half_ends(strip: np.ndarray, u0: float, visible: Range) -> tuple[np.ndarray, Range, Range, tuple[Range, ...]]:
    """ハーフ判の cover_film_ends。送り穴の外側の余白にも透過光が来ている所だけを、フィルムの外とみなす。

    コマの間が広く、濃いコマに挟まれた間が、カメラの補正で透過光と同じくらい明るく写るため。最後の値は、余白が
    両側とも写っていない(写真の外か、ホルダーなどに隠れた)ので、切り口かコマの間かを決められない長手方向の
    範囲 [mm]。塗りつぶさずに残す
    """
    return _cover(strip, u0, visible, rebate=True)


def _cover(strip: np.ndarray, u0: float, visible: Range, rebate: bool) -> tuple[np.ndarray, Range, Range, tuple[Range, ...]]:
    levels = _light_level(strip, u0)
    if levels is None:
        return strip, WHOLE, WHOLE, ()
    light, base = levels
    n = strip.shape[1]
    lit = strip > light
    a, b = (round((x - V0) * _S) for x in C.COARSE_V)
    u = u0 + (np.arange(n) + 0.5) / _S
    seen = np.flatnonzero((u > visible[0]) & (u < visible[1]))
    first, last = int(seen[0]), int(seen[-1]) + 1
    outside, partly = _outside_columns(lit[a:b])
    first, last = _light_box(strip, base - C.END_GAP_MIN, partly, a, b, first, last)
    if first >= last:
        return strip, WHOLE, WHOLE, ()
    outside = outside[first:last]
    for side in (slice(None), slice(None, None, -1)):  # 端から続く列は、割合が低めでもフィルムの外
        outside[side][:int(np.argmin(np.append(partly[first:last][side], False)))] = True
    ends = np.flatnonzero(np.diff(np.concatenate([[False], outside, [False]]).astype(np.int8))) + first
    runs = ends.reshape(-1, 2)
    border = (runs[:, 0] == first) | (runs[:, 1] == last)  # 写真の端で切れていて、本当はもっと続いている
    runs = runs[runs[:, 1] - runs[:, 0] >= np.where(border, C.END_RUN_AT_BORDER, C.END_RUN) * _S]
    unsure = ()
    if rebate and len(runs):
        shown = strip >= base - C.END_GAP_MIN  # 未露光部より暗い所は、写真の外か、ホルダーなどに隠れた所
        off = [_is_off_film(lit, shown, *r) for r in runs]
        unsure = tuple((float(u0 + i / _S), float(u0 + j / _S)) for (i, j), x in zip(runs, off) if x is None)
        runs = runs[[bool(x) for x in off]]
    if not len(runs):
        return strip, WHOLE, WHOLE, unsure

    # 透過光で区切られた区間のうち、最も長いものがこのフィルム
    bounds = np.concatenate([[first], *runs, [last]]).reshape(-1, 2)
    begin, end = bounds[np.argmax(bounds[:, 1] - bounds[:, 0])]
    middle = int(begin + end) // 2
    near = round(C.END_REACH * _S) if rebate else n  # コマの間も明るいので、切り口の近くだけを測る
    lo, hi = WHOLE
    lo_mid, hi_mid = WHOLE
    if end < last and (found := _cover_right(strip, _lit_beyond(lit, end, last), max(middle, end - near), a, b)):
        strip, x, x_mid = found
        hi, hi_mid = float(u0 + x / _S), float(u0 + x_mid / _S)
    if begin > first and (found := _cover_right(strip[:, ::-1], _lit_beyond(lit[:, ::-1], n - begin, n - first),
                                          max(n - middle, n - begin - near), a, b)):
        strip, x, x_mid = found[0][:, ::-1], found[1], found[2]
        lo, lo_mid = float(u0 + (n - x) / _S), float(u0 + (n - x_mid) / _S)
    return np.ascontiguousarray(strip), (lo, hi), (lo_mid, hi_mid), unsure


def _is_off_film(lit: np.ndarray, shown: np.ndarray, i: int, j: int) -> bool | None:
    """列 i〜j で、送り穴の外側の余白にも透過光が来ているか。コマの間なら、余白にはフィルムがある。

    余白のうち、写真に写っている(shown)所だけで調べる。両側とも写っていなければ、分からないので None
    """
    near, far = C.END_REBATE
    rows = [slice(*(round((v - V0) * _S) for v in r)) for r in ((-far, -near), (C.ROW_GAP + near, C.ROW_GAP + far))]
    share = [lit[r, i:j][seen].mean() for r in rows if (seen := shown[r, i:j]).mean() >= C.END_REBATE_SEEN]
    return min(share) >= C.END_REBATE_LIT if share else None


def _outside_columns(lit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """コマの高さの明るい画素 lit から、列ごとに (フィルムの外か, 写真の端から続いていればフィルムの外か)。

    傾いた切り口は、写真の端では高さの一部にしか写らないので、端では割合が低くてもよい。ただし、コマの間の
    反射と間違えないように、明るい所と暗い所の境目がはっきりしている列だけにする(反射はまだらになる)
    """
    m = round(C.BAND * _S)
    n_bands = len(lit) // m
    bands = lit[:n_bands * m].reshape(n_bands, m, -1).mean(1)
    mixed = ((bands > C.END_MIXED[0]) & (bands < C.END_MIXED[1])).sum(0)
    share = lit.mean(0)
    outside = share >= C.END_COLUMN
    return outside, outside | ((share >= C.END_COLUMN_AT_BORDER) & (mixed <= C.END_MIXED_MAX))


def _light_box(strip: np.ndarray, dark: float, partly: np.ndarray, a: int, b: int, first: int, last: int,
               ) -> tuple[int, int]:
    """写っている列 first〜last から、両端の、dark より暗い列(ライトボックスの外)を除いた範囲。a〜b は、コマの高さの行

    その手前で切れている透過光を、写真の端で切れたものと同じに扱うため。ライトボックスの端はぼけて暗くなるので、
    その分も除く。隣のコマの像も暗いが、送り穴の列(穴と、穴の間の未露光部)は明るいので、見分けて残す
    """
    rows = [slice(*(round((v + d - V0) * _S) for d in (-C.END_SAMPLE_V, C.END_SAMPLE_V))) for v in (0.0, C.ROW_GAP)]

    def is_film(i, j):
        return min(np.median(strip[r, i:j]) for r in rows) >= dark

    found = np.flatnonzero(np.median(strip[a:b, first:last], 0) >= dark)
    if not len(found):
        return first, first
    lo, hi = first + int(found[0]), first + int(found[-1]) + 1
    k, near = round(C.END_BOX_BLUR * _S), round(C.END_BOX_BEYOND * _S)
    if lo > first and not is_film(max(lo - near, first), lo):
        first = lo + int(np.argmax(partly[lo:min(lo + k, hi)]))
    if hi < last and not is_film(hi, min(hi + near, last)):
        last = hi - int(np.argmax(partly[max(hi - k, lo):hi][::-1]))
    return first, last


def _light_level(strip: np.ndarray, u0: float) -> tuple[np.ndarray, float] | None:
    """(これより明るければ透過光とみなす値 (行, 列), 未露光部の明るさ)。透過光と未露光部を測れなければ None。

    送り穴の中が透過光、穴と穴の間が未露光部。照明のむらがあるので、透過光は平面で当てはめる
    """
    h, n = strip.shape
    light, base = [], []
    for i in range(int(np.ceil(u0 / C.PITCH)), int(np.floor((u0 + n / _S) / C.PITCH)) + 1):
        for v in (0.0, C.ROW_GAP):
            for u, out in ((i * C.PITCH, light), ((i + 0.5) * C.PITCH, base)):
                x = _sample(strip, u0, u, v)
                if x is not None:
                    out.append((u, v, x))
    if len(light) < C.END_LIGHT_MIN or not base:
        return None
    light, base = np.array(light), np.array(base)
    # 切り口の外では、穴の間も透過光になる。半分より広くフィルムの外が写っていても、未露光部だけで明るさを決める
    film = base[base[:, 2] < np.median(light[:, 2]) - C.END_GAP_MIN, 2]
    if not len(film):
        return None
    # ライトボックスの外などの暗い所は透過光ではない。混ぜると、当てはめる平面が傾く
    light = light[light[:, 2] > np.median(film)]
    if len(light) < C.END_LIGHT_MIN:
        return None

    def terms(u, v):
        return np.stack([np.ones_like(u), u / 25, v / C.ROW_GAP], -1)

    coef, _ = _robust(terms(light[:, 0], light[:, 1]), light[:, 2], C.END_LIGHT_NOISE)
    gap = terms(base[:, 0], base[:, 1]) @ coef - base[:, 2]
    base = base[gap > C.END_GAP_MIN, 2]
    gap = gap[gap > C.END_GAP_MIN]
    if len(gap) < C.END_BASE_MIN:
        return None
    half = min(float(np.percentile(gap, 25)), C.END_GAP_MAX) / 2  # かぶった所では差が大きくなるので、小さい方を使う
    u, v = u0 + (np.arange(n) + 0.5) / _S, V0 + (np.arange(h) + 0.5) / _S
    level = (coef[0] + coef[1] * u / 25 + (coef[2] * v / C.ROW_GAP)[:, None] - half).astype(np.float32)
    return level, float(np.median(base))


def _sample(strip: np.ndarray, u0: float, u: float, v: float) -> float | None:
    """(u, v) の周りの明るさ。写真の外にかかっていれば None"""
    i0, i1 = (round((u + d - u0) * _S) for d in (-C.END_SAMPLE_U, C.END_SAMPLE_U))
    j0, j1 = (round((v + d - V0) * _S) for d in (-C.END_SAMPLE_V, C.END_SAMPLE_V))
    if i0 < 0 or i1 > strip.shape[1]:
        return None
    x = strip[j0:j1, i0:i1]
    return None if (x < C.END_DARK).mean() > 0.02 else float(np.median(x))


def _robust(A: np.ndarray, y: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """最小二乗。外れ値の重みを下げる。(係数, 残差の大きさ)"""
    w = np.ones(len(y))
    for _ in range(C.END_REWEIGHTS):
        coef = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        err = np.abs(y - A @ coef)
        w = 1 / (1 + (err / (2 * (1.48 * np.median(err) + noise))) ** 2)
    return coef, err


def _lit_beyond(lit: np.ndarray, end: int, last: int) -> np.ndarray:
    """右側の切り口 end から写真の端 last までが短すぎて測れないときは、端の先にも透過光が続いているとみなす"""
    k = round(C.END_RUN * _S)
    return np.pad(lit[:, :last], ((0, 0), (0, k)), constant_values=True) if last - end < k else lit


def _cover_right(strip: np.ndarray, lit: np.ndarray, middle: int, a: int, b: int,
                 ) -> tuple[np.ndarray, float, float] | None:
    """右側の切り口より外を塗りつぶす。(帯, 最も内側の切り口の列, 中央の行での列)。

    middle: 切り口を探し始める列。a〜b は、切り口を測る行の範囲
    """
    m, k, f = round(C.BAND * _S), round(C.END_RUN * _S), round(C.END_FILL * _S)
    n_bands = (b - a) // m
    bands = lit[a:a + n_bands * m, middle:].reshape(n_bands, m, -1).mean(1) > 0.5
    count = np.cumsum(np.pad(bands, ((0, 0), (1, 0))), axis=1)
    run = count[:, k:] - count[:, :-k] == k  # ここから k 列続けて透過光
    has = run.any(1)
    if has.sum() < C.END_BANDS_MIN:
        return None

    def terms(t):
        return np.stack([np.ones_like(t), t, t * t], -1)

    def along(row):  # 測る範囲で ±1。外側は端の値で止める
        return np.clip((row - (a + b) / 2) / ((b - a) / 2), -1, 1)

    t = along(a + (np.flatnonzero(has) + 0.5) * m)
    coef, _ = _robust(terms(t), middle + run.argmax(1)[has].astype(float), C.END_CURVE_NOISE * _S)
    line = terms(along(np.arange(len(strip)) + 0.5)) @ coef
    n = strip.shape[1]
    stop = np.clip(np.round(line - C.END_RIM * _S).astype(int), f, n)[:, None]
    inner = np.take_along_axis(strip, stop + np.arange(-f, 0), 1).mean(1, keepdims=True)
    return np.where(np.arange(n) >= stop, inner, strip), float(line[a:b].min()), float(line[(a + b) // 2])
