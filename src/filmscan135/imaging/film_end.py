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


def cover_film_ends(strip: np.ndarray, u0: float, visible: tuple[float, float],
                    ) -> tuple[np.ndarray, tuple[float, float]]:
    """切り口より外を、すぐ内側の明るさで塗りつぶした帯と、フィルムのある長手方向の範囲 [mm]。

    範囲の端は、コマの高さの中で最も内側に来る切り口の位置。切り口が写っていない側は ±inf で、
    両側ともなければ帯をそのまま返す
    """
    light = _light_level(strip, u0)
    if light is None:
        return strip, WHOLE
    n = strip.shape[1]
    lit = strip > light
    a, b = (round((x - V0) * _S) for x in C.COARSE_V)
    u = u0 + (np.arange(n) + 0.5) / _S
    seen = np.flatnonzero((u > visible[0]) & (u < visible[1]))
    first, last = int(seen[0]), int(seen[-1]) + 1
    outside = lit[a:b, first:last].mean(0) >= C.END_COLUMN
    ends = np.flatnonzero(np.diff(np.concatenate([[False], outside, [False]]).astype(np.int8))) + first
    runs = ends.reshape(-1, 2)
    border = (runs[:, 0] == first) | (runs[:, 1] == last)  # 写真の端で切れていて、本当はもっと続いている
    runs = runs[runs[:, 1] - runs[:, 0] >= np.where(border, C.END_RUN_AT_BORDER, C.END_RUN) * _S]
    if not len(runs):
        return strip, WHOLE

    # 透過光で区切られた区間のうち、最も長いものがこのフィルム
    bounds = np.concatenate([[first], *runs, [last]]).reshape(-1, 2)
    begin, end = bounds[np.argmax(bounds[:, 1] - bounds[:, 0])]
    middle = int(begin + end) // 2
    lo, hi = WHOLE
    if end < last and (found := _cover_right(strip, _lit_beyond(lit, end, last), middle, a, b)):
        strip, x = found
        hi = float(u0 + x / _S)
    if begin > first and (found := _cover_right(strip[:, ::-1], _lit_beyond(lit[:, ::-1], n - begin, n - first), n - middle, a, b)):
        strip, x = found[0][:, ::-1], found[1]
        lo = float(u0 + (n - x) / _S)
    return np.ascontiguousarray(strip), (lo, hi)


def _light_level(strip: np.ndarray, u0: float) -> np.ndarray | None:
    """これより明るければ透過光とみなす値 (行, 列)。透過光と未露光部を測れなければ None。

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

    def terms(u, v):
        return np.stack([np.ones_like(u), u / 25, v / C.ROW_GAP], -1)

    coef, _ = _robust(terms(light[:, 0], light[:, 1]), light[:, 2], C.END_LIGHT_NOISE)
    gap = terms(base[:, 0], base[:, 1]) @ coef - base[:, 2]
    gap = gap[gap > C.END_GAP_MIN]  # 切り口の外では、穴の間も透過光になる
    if len(gap) < C.END_BASE_MIN:
        return None
    half = min(float(np.percentile(gap, 25)), C.END_GAP_MAX) / 2  # かぶった所では差が大きくなるので、小さい方を使う
    u, v = u0 + (np.arange(n) + 0.5) / _S, V0 + (np.arange(h) + 0.5) / _S
    return (coef[0] + coef[1] * u / 25 + (coef[2] * v / C.ROW_GAP)[:, None] - half).astype(np.float32)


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


def _cover_right(strip: np.ndarray, lit: np.ndarray, middle: int, a: int, b: int) -> tuple[np.ndarray, float] | None:
    """右側の切り口より外を塗りつぶす。(帯, 最も内側の切り口の列)。a〜b は、切り口を測る行の範囲"""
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
    return np.where(np.arange(n) >= stop, inner, strip), float(line[a:b].min())
