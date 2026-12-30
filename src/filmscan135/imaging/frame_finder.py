"""コマの縁を、検出用の帯から探す(設計書4.4、4.5)。

帯は自然対数輝度の float32。1行が幅方向の1つの位置、列が長手方向(40px/mm、左端が u0)。
計算の手順と値は参照実装と同じ。変えるときは設計書と参照実装も合わせること。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.models import EdgeCurve, EdgeSource, FrameFormat
from . import constants as C
from .lattice import wrap
from .strip import V0

_S = C.STRIP_PPM


def _grid(limit: float, step: float) -> np.ndarray:
    """-limit から limit まで、両端を含む"""
    return np.arange(-limit, limit + step / 2, step)


def _rows(strip: np.ndarray, v: tuple[float, float], ppm: int) -> np.ndarray:
    """v の範囲を BAND ごとの束に分け、束の中で平均する"""
    n = round(C.BAND * ppm)
    a, b = (round((x - V0) * ppm) for x in v)
    a, b = a, a + (b - a) // n * n
    return strip[a:b].reshape(-1, n, strip.shape[1]).mean(1)


def _step(x: np.ndarray, width: int, gap: int) -> np.ndarray:
    """各列での段差(右側の平均 − 左側の平均)。端の列は 0"""
    c = np.cumsum(np.insert(x, 0, 0, axis=1), axis=1)
    n = x.shape[1]
    out = np.zeros_like(x)
    i = np.arange(width + gap, n - width - gap)
    right = c[:, i + gap + width] - c[:, i + gap]
    left = c[:, i - gap] - c[:, i - gap - width]
    out[:, i] = (right - left) / width
    return out


# ---------------------------------------------------------------- 粗探索


@dataclass(frozen=True)
class Coarse:
    center: float
    width: float
    margin: float  # 1mm以上離れた次点との得点差。次点になる候補がなければ inf
    widths: tuple[float, float] = C.COARSE_WIDTHS  # 探したコマ長の範囲

    @property
    def at_width_limit(self) -> bool:
        lo, hi = self.widths
        half = C.COARSE_WIDTH_STEP / 2
        return self.width < lo + half or self.width > hi - half


def _vote(d: np.ndarray) -> np.ndarray:
    """d = 縁の外側が内側より明るい量"""
    r = d / C.STEP_TAU
    return np.where(d > 0, np.clip(r, 0, 1), C.BRIGHT_PENALTY * np.clip(r, -1, 0))


def _along_bow(votes: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """弓なりの縁に沿って平均した得点。shifts は (弓, 束) ごとの列のずれ"""
    n, width = votes.shape
    rows, cols = np.arange(n)[:, None], np.arange(width)
    votes = votes.astype(np.float64)
    out = np.stack([votes[rows, (cols + q[:, None]) % width].sum(0) for q in shifts]) / n
    k = C.COARSE_BORDER_PX
    out[:, :k] = out[:, width - k:] = 0
    return out


def coarse(strip: np.ndarray, u0: float, u1: float, phis: list[float] | None = None,
           near: float | None = None, widths: tuple[float, float] | None = None,
           allowed: Callable[[np.ndarray], np.ndarray] | None = None, fmt: FrameFormat = C.FULL,
           around: float | None = None) -> Coarse:
    """コマの左右の縁と、コマ送りだけ離れた隣のコマの縁を同時に照合する。

    phis: 許す位相の一覧(空なら制限しない)。near: 手動の中心。あれば位相は見ない。widths: コマ長の範囲。
    around: 探す範囲の中央。なければ帯の中央。
    allowed: 中心の一覧から、許すものを選ぶ関数。1つも許されなければ、margin は -inf
    """
    s = C.COARSE_PPM
    half = cv2.resize(strip, None, fx=s / _S, fy=s / _S, interpolation=cv2.INTER_AREA)
    x = _rows(half, C.COARSE_V, s)
    step = _step(x, round(C.COARSE_WINDOW * s), round(C.COARSE_GAP * s))
    t = np.linspace(-1, 1, len(x))
    bows = _grid(C.COARSE_BOW, C.CURVE_STEP)
    shifts = np.round(bows[:, None] * (1 - t**2) * s).astype(int)
    left = _along_bow(_vote(-step), shifts)
    right = _along_bow(_vote(step), shifts)[::-1]  # 反ったフィルムでは、左右の弓が逆向きになる

    widths = widths or fmt.widths
    mid, reach = (u0 + u1) / 2 if around is None else around, fmt.pitch / 2
    centers = np.arange(mid - reach, mid + reach, C.COARSE_STEP)

    def at(score, u):  # 帯の外は、端の列(0にしてある)を読む
        return score[:, np.clip(np.round((u - u0) * s).astype(int), 0, score.shape[1] - 1)]

    best = np.full(len(centers), -np.inf)
    width = np.zeros(len(centers))
    lo, hi = widths
    for w in np.arange(lo, hi + C.COARSE_WIDTH_STEP / 2, C.COARSE_WIDTH_STEP):
        a, b = centers - w / 2, centers + w / 2
        score = (at(left, a) + at(right, b) + at(left, a + fmt.pitch) + at(right, b - fmt.pitch)).max(0)
        up = score > best
        best[up], width[up] = score[up], w

    if near is not None:
        near = np.clip(near, centers[0], centers[-1])  # 探す範囲の外なら、最も近い所を見る
        best[np.abs(centers - near) >= C.PHASE_TOL] = -np.inf
    elif phis:
        best[np.min([np.abs(wrap(centers - p)) for p in phis], 0) >= C.PHASE_TOL] = -np.inf
    if allowed is not None:
        best[~allowed(centers)] = -np.inf
    i = int(np.argmax(best))
    other = best[np.abs(centers - centers[i]) > C.COARSE_ALT].max()
    margin = float(best[i] - other) if np.isfinite(best[i]) else -np.inf
    return Coarse(float(centers[i]), float(width[i]), margin, widths)


# ---------------------------------------------------------------- 精密化


def _fit_curve(step: np.ndarray, at: float, t: np.ndarray, reach: float, tilt: float, bow: float,
               ) -> tuple[float, float, float, float]:
    """at の周りで x(t) = pos + tilt·t + bow·(1−t²) を総当たりし、(posのずれ, 傾き, 弓, 得点) を返す。

    step は、行が縁に沿った束(位置 t)、列が縁を横切る向き。at は左端からの距離 [mm]。
    濃い像では得点が頭打ちになり、前後約0.1mmが同点になる。ほぼ同点の中では、頭打ちにしない段差が
    最大のものを選ぶ。得点は、選んだものではなく最高点を返す
    """
    c = np.clip(step, -C.EDGE_CAP, C.EDGE_CAP)
    c = np.where(c < 0, C.BRIGHT_PENALTY * c, c)
    offsets, tilts, bows = _grid(reach, C.REFINE_STEP), _grid(tilt, C.CURVE_STEP), _grid(bow, C.CURVE_STEP)
    x = at + tilts[:, None] * t + bows[:, None, None] * (1 - t**2)  # (弓, 傾き, 束)
    x = np.round((x[..., None] + offsets) * _S).astype(int)
    inside = (x >= 0) & (x < c.shape[1])
    x = np.clip(x, 0, c.shape[1] - 1)
    row = np.arange(len(c))
    score = np.where(inside, c[row[:, None], x], 0).mean(2) / C.EDGE_CAP
    k, j, i = np.nonzero(score >= score.max() - C.EDGE_TIE)
    strength = np.where(inside[k, j, :, i], step[row, x[k, j, :, i]], 0).mean(1, dtype=float)
    n = int(np.argmax(strength))
    return float(offsets[i[n]]), float(tilts[j[n]]), float(bows[k[n]]), float(score.max())


def _refine(step: np.ndarray, pos: float, origin: float, t: np.ndarray, reach: float, tilt: float, bow: float,
            ) -> EdgeCurve:
    offset, a, b, score = _fit_curve(step, pos - origin, t, reach, tilt, bow)
    return EdgeCurve(float(pos + offset), a, b, score, EdgeSource.MEASURED)


def refine_lr(strip: np.ndarray, u0: float, center: float, width: float) -> tuple[EdgeCurve, EdgeCurve]:
    """左右の縁。t は幅方向。

    縁が探す範囲の少し外にあると、傾きと弓で無理に届かせるので、中央は合っても四隅が歪む。範囲の端の近くで
    見つけた縁は、そこからもう一度当てはめ、はっきりした縁としてもっとよく合えば、そちらを使う
    """
    x = _rows(strip, C.LR_V, _S)
    step = _step(x, round(C.REFINE_WINDOW * _S), 0)
    t = np.linspace(-1, 1, len(x))

    def find(sign):
        start = center + sign * width / 2
        e = _refine(sign * step, start, u0, t, C.LR_RANGE, C.LR_TILT, C.LR_BOW)
        if abs(e.pos - start) < C.LR_RANGE - C.LR_TILT - C.REFINE_STEP / 2:
            return e
        again = _refine(sign * step, e.mid, u0, t, C.LR_TILT, C.LR_TILT, C.LR_BOW)
        return again if again.score >= C.STRONG and again.score > e.score + C.EDGE_TIE else e

    return find(-1), find(1)


def refine_tb(strip: np.ndarray, u0: float, left: float, right: float, top: float, bottom: float,
              reach: float) -> tuple[EdgeCurve, EdgeCurve]:
    """上下の縁。t は長手方向で、left と right(辺の中央)が ±1。送り穴の横はハレーションで乱れるので使わない"""
    n = round(C.BAND * _S)
    i0 = max(int((left + C.TB_CORNER - u0) * _S), 0)
    i1 = min(int((right - C.TB_CORNER - u0) * _S), strip.shape[1])
    m = max(i1 - i0, 0) // n
    u = (u0 + (np.arange(i0, i0 + m * n) + 0.5) / _S).reshape(m, n)
    clear = (np.abs(wrap(u)) > C.TB_HOLE_CLEAR).all(1)
    if not clear.any():  # コマがほとんど写っていない。測っていないので、渡された位置をそのまま返す
        return tuple(EdgeCurve(p, 0.0, 0.0, 0.0, EdgeSource.PLACEHOLDER) for p in (top, bottom))
    x = strip[:, i0:i0 + m * n].reshape(len(strip), m, n).mean(2)[:, clear].T
    t = (u.mean(1)[clear] - (left + right) / 2) / ((right - left) / 2)
    step = _step(x, round(C.REFINE_WINDOW * _S), 0)
    return (_refine(-step, top, V0, t, reach, C.TB_TILT, C.TB_BOW),
            _refine(step, bottom, V0, t, reach, C.TB_TILT, C.TB_BOW))
