"""ネガポジ反転: 未露光部を基準にした濃度と、階調(設計書4.9)。

階調の値は DisplayStrip から1回だけ決め、プレビューと書き出しの両方で使う。別々に求めると、
解像度の違いで明るさが変わるため。計算の手順は参照実装と同じ(なめらかな量を粗く計算して広げるので、値はわずかに違う)。
変えるときは設計書と参照実装も合わせること。
"""

from __future__ import annotations

import cv2
import numpy as np

from ..core.models import DisplayStrip, FrameBox, ToneParams, ToneSettings
from . import constants as C
from .loader import Luma
from .strip import cut_size, frame_uv, read_strip, spread

_S = C.STRIP_PPM
LN10 = float(np.log(10))
_BLOCK = 256  # 一度に計算する行数。全体を一度に計算すると、写真1枚で約150MBを余分に使う

_x = np.arange(256, dtype=np.float32) / 255
SRGB_TO_LINEAR = np.where(_x <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_luminance(rgb: np.ndarray, luma: Luma) -> np.ndarray:
    """線形輝度 float32。伝達関数は sRGB も Display P3 も同じ。検出には使わない(4.1)"""
    out = np.empty(rgb.shape[:2], np.float32)
    weights = np.array([luma], np.float32)
    for i in range(0, len(rgb), _BLOCK):
        out[i:i + _BLOCK] = cv2.transform(cv2.LUT(rgb[i:i + _BLOCK], SRGB_TO_LINEAR), weights)
    return np.maximum(out, C.LUM_MIN, out=out)


# ---------------------------------------------------------------- 未露光面


def _terms(u, v, center: float) -> np.ndarray:
    u, v = (u - center) / C.BASE_SCALE[0], (v - C.ROW_GAP / 2) / C.BASE_SCALE[1]
    return np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], -1)


def base_level(p: ToneParams, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """未露光部の明るさ(自然対数)。面を使わないコマでは一定"""
    if p.surface is None:
        return np.full(np.shape(u), p.flat_level)
    return np.clip(_terms(u, v, p.surface_center) @ np.array(p.surface),
                   p.surface_top - C.BASE_SPAN, p.surface_top + C.BASE_OVER)


def _base_samples(d: DisplayStrip, box: FrameBox) -> np.ndarray:
    """コマを囲む未露光部(左右のコマ間と、孔の間の余白)の (u, v, 明るさ)"""
    if not d.holes:
        return _quad_samples(d, box)
    left, right = box.left.mid, box.right.mid
    near, far = C.SIDE_GAP
    areas = []
    for v in range(*C.SIDE_V):
        areas.append((left - far, left - near, v, v + 1))
        areas.append((right + near, right + far, v, v + 1))
    for i in range(int(np.floor(left / C.PITCH)), int(np.ceil(right / C.PITCH)) + 1):
        u = (i + 0.5) * C.PITCH
        for v in (0, C.ROW_GAP):
            areas.append((u - C.HOLE_GAP_U, u + C.HOLE_GAP_U, v - C.HOLE_GAP_V, v + C.HOLE_GAP_V))
    lo, hi = d.film[0] + C.END_RIM, d.film[1] - C.END_RIM
    found = []
    for ua, ub, va, vb in areas:
        if ua < lo or ub > hi:  # 切り口の外の透過光は、未露光部ではない
            continue
        i0, i1 = (int(round((u - d.u0) * _S)) for u in (ua, ub))
        j0, j1 = (int(round((v - d.v0) * _S)) for v in (va, vb))
        if i0 < 0 or i1 >= d.ln_lum.shape[1]:
            continue
        x = d.ln_lum[j0:j1, i0:i1]
        if x.min() > C.SAMPLE_MIN:
            found.append(((ua + ub) / 2, (va + vb) / 2, float(np.median(x))))
    return np.array(found).reshape(-1, 3)


def _quad_samples(d: DisplayStrip, box: FrameBox) -> np.ndarray:
    """送り穴のないフィルムの未露光部。四辺のすぐ外を、辺に沿って1単位ごとに測る"""
    a = np.linspace(*C.QUAD_BASE, 7)
    across, along = (box.left.pos, box.right.pos), (box.top.pos, box.bottom.pos)
    sides = []
    for e, sign, (lo, hi), upright in ((box.left, -1, along, True), (box.right, 1, along, True),
                                       (box.top, -1, across, False), (box.bottom, 1, across, False)):
        n = max(int(hi - lo) - 1, 1)
        s = lo + 0.5 + (hi - lo - 1) * (np.arange(n * 8) + 0.5) / (n * 8)  # 角の0.5単位は使わない
        at = e.at((2 * s - lo - hi) / (hi - lo))[:, None] + sign * a
        s = np.repeat(s[:, None], len(a), 1)
        u, v = (at, s) if upright else (s, at)
        x = read_strip(d, u.astype(np.float32), v.astype(np.float32)).reshape(n, -1)
        ok = x.min(1) > C.SAMPLE_MIN
        sides.append(np.stack([u.reshape(n, -1).mean(1), v.reshape(n, -1).mean(1), np.median(x, 1)], 1)[ok])
    sides = [q for q in sides if len(q)]
    if not sides:
        return np.empty((0, 3))
    level = np.median([np.median(q[:, 2]) for q in sides])
    return np.concatenate([q for q in sides if np.median(q[:, 2]) <= level + C.QUAD_BASE_OVER])


def _fit_base(d: DisplayStrip, box: FrameBox) -> tuple[tuple[float, ...], float, float] | None:
    """未露光面の (係数, 基準の u, 明るさの目安)。標本が足りないか、1列だけか、ばらつくなら None"""
    q = _base_samples(d, box)
    if len(q) < C.BASE_POINTS:
        return None
    top = float(np.percentile(q[:, 2], C.BASE_TOP))
    q = q[q[:, 2] > top - C.BASE_SPAN]  # かぶった側は、未露光部より大きく暗い
    if len(q) < C.BASE_POINTS or np.ptp(q[:, 0]) == 0:  # 縁の外の1列だけでは、左右の傾きが丸め誤差で決まってしまう
        return None
    center = box.center
    A, y = _terms(q[:, 0], q[:, 1], center), q[:, 2]
    ridge = np.diag([0, 0, 0, C.BASE_RIDGE, C.BASE_RIDGE, C.BASE_RIDGE])
    w = np.ones(len(q))
    for _ in range(C.BASE_REWEIGHTS):  # 像やかぶりが混じった標本は必ず暗い側に外れるので、暗い側を強く落とす
        coef = np.linalg.solve(A.T @ (A * w[:, None]) + ridge, A.T @ (y * w))
        r = y - A @ coef
        width = 1.48 * np.median(np.abs(r)) + C.BASE_NOISE
        w = 1 / (1 + (r / np.where(r < 0, width, 3 * width)) ** 2)
    if 1.48 * np.median(np.abs(r)) >= C.BASE_RESIDUAL:
        return None
    return tuple(float(x) for x in coef), center, top


# ---------------------------------------------------------------- 階調


def density_range(density: np.ndarray, inside: np.ndarray | None = None) -> tuple[float, float, float]:
    """画像の部分の濃度から (lo, hi, 自動の gamma) を決める。inside が偽の画素(写真の外)は使わない"""
    h, w = density.shape
    k = max(1, round(min(h, w) / C.D_SAMPLES))
    a, b = C.D_BORDER, 1 - C.D_BORDER
    part = np.s_[int(a * h):int(b * h):k, int(a * w):int(b * w):k]
    x = density[part] if inside is None else density[part][inside[part]]
    x = np.maximum(x, 0)
    lo, hi = (float(q) for q in np.percentile(x, [C.D_LOW, C.D_HIGH]))
    hi = max(hi, lo + C.D_RANGE_MIN)
    median = float(np.clip(np.median((x - lo) / (hi - lo)), *C.MEDIAN_LIMIT))
    return lo, hi, float(np.clip(np.log(median) / np.log(C.TONE_MID), *C.GAMMA_AUTO))


def measure_tone(d: DisplayStrip, box: FrameBox) -> ToneParams:
    """自動の階調。手動の補正(ToneSettings)は含まない。枠が変わったときだけやり直す。d は、縮めていない帯"""
    width, height = (int(x * _S) for x in cut_size(box, False))
    u, v = frame_uv(box, width, height, C.GRID_STEP)
    x = read_strip(d, spread(u, width, height), spread(v, width, height))
    inside = x > C.OUTSIDE_BELOW
    base = _fit_base(d, box)
    if base is None:
        flat = float(np.percentile(x[inside], C.FLAT_TOP))
        p = ToneParams(None, box.center, 0.0, flat, 0.0, 0.0, 1.0)
    else:
        p = ToneParams(*base, 0.0, 0.0, 0.0, 1.0)
    lo, hi, gamma = density_range((spread(base_level(p, u, v), width, height) - x) / LN10, inside)
    return ToneParams(p.surface, p.surface_center, p.surface_top, p.flat_level, lo, hi, gamma)


def apply_tone(density: np.ndarray, p: ToneParams, t: ToneSettings, perforation: bool = False) -> np.ndarray:
    """濃度 → ポジ float32、0〜1。density は、0で切り捨てない値(送り穴では負)"""
    span = p.hi - p.lo
    lo, hi = p.lo + t.black * span, p.hi - t.white * span
    gamma = p.gamma if t.gamma is None else t.gamma
    # 黒と白をどちらも限度まで上げると幅が0になる。そのときは2値になるだけで、計算は壊さない
    x = np.clip((np.maximum(density, 0) - lo) / max(hi - lo, 1e-6), 0, 1) ** (1 / gamma)
    if perforation:  # 縁を真っ黒にすると送り穴と区別できないので、黒側に余裕を作る
        x = (1 - C.PERF_BLACK) * x + C.PERF_BLACK * np.clip((density + C.PERF_DENSITY) / C.PERF_DENSITY, 0, 1)
    return x.astype(np.float32, copy=False)
