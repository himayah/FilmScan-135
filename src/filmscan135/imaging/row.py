"""ハーフ判: 1枚の写真に写っているコマの並びと、フィルムの反りを、同時に求める(設計書4.11)。

フィルムが反っていると、中央が送り穴の列より浮き(または沈み)、その分だけ大きく(小さく)写る。写像は送り穴だけで
決めるので、コマの縁は外側へ弓なりに見え、コマの間隔も規格の19mmより長く見える。通常サイズは写真の中央に1コマ
だけなので左右で打ち消し合うが、ハーフ判では中央から外れたコマを測るので、先に反りをならす。

1枚の写真の全部の縁を、コマ送り19mmの1つの並びとして同時に照合するので、薄い像や、像の中の線に惑わされにくい。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core.models import FrameFormat
from . import constants as C
from .frame_finder import _S, _rows, _step, _vote


@dataclass(frozen=True)
class Row:
    center: float  # どれか1コマの中心。ほかのコマは、ここからコマ送りの整数倍だけ離れている
    curl: tuple[float, float]  # FilmMap.curl
    score: float  # 写っている縁の得点の和


def find_row(strip: np.ndarray, u0: float, seen: tuple[float, float], middle: float, fmt: FrameFormat) -> Row:
    """strip: 反りをならす前の帯。seen: フィルムの写っている範囲。middle: 写真の中央の u"""
    s = C.COARSE_PPM
    x = _rows(cv2.resize(strip, None, fx=s / _S, fy=s / _S, interpolation=cv2.INTER_AREA), C.COARSE_V, s)
    step = _step(x, round(C.COARSE_WINDOW * s), round(C.COARSE_GAP * s))
    votes = np.stack([_vote(-step), _vote(step)])  # 左の縁、右の縁
    n_bands, n = x.shape
    u = u0 + (np.arange(n) + 0.5) / s
    t = (C.COARSE_V[0] + (np.arange(n_bands) + 0.5) * C.BAND - C.ROW_GAP / 2) / (C.ROW_GAP / 2)
    lift = (1 - t * t)[:, None]
    bands = np.arange(n_bands)[:, None]
    hidden = (u < seen[0] + C.ROW_BORDER) | (u > seen[1] - C.ROW_BORDER)
    slack = np.ones((1, 2 * round(C.ROW_SLACK * s) + 1), np.uint8)

    # コマ送りごとに折りたたむと、すべてのコマの縁が同じ位置に重なる
    period = round(fmt.pitch * s)
    turns = np.arange(np.floor(u[0] / fmt.pitch), np.ceil(u[-1] / fmt.pitch) + 1)[:, None] * fmt.pitch
    at = np.round((turns + np.arange(period) / s - u0) * s - 0.5).astype(int)
    on = (at >= 0) & (at < n)
    at = np.clip(at, 0, n - 1)
    lo, hi = fmt.widths
    halves = np.round(np.arange(lo, hi + C.ROW_WIDTH_STEP / 2, C.ROW_WIDTH_STEP) / 2 * s).astype(int)

    def match(curl: float, zero: float) -> tuple[float, float, Row]:
        i = np.round((u + curl * lift * (u - zero) - u0) * s - 0.5).astype(int)
        inside = (i >= 0) & (i < n)
        line = np.where(inside, votes[:, bands, np.clip(i, 0, n - 1)], 0).mean(1).astype(np.float32)
        line = cv2.dilate(line, slack)
        line[:, hidden] = 0
        left, right = np.where(on, line[:, at], 0).sum(1)
        total = np.max([np.roll(left, h) + np.roll(right, -h) for h in halves], 0)
        k = int(np.argmax(total))
        cost = ((curl - C.ROW_CURL) / C.ROW_CURL_SD) ** 2 + ((zero - middle) / C.ROW_ZERO_SD) ** 2
        return float(total[k]) - C.ROW_PRIOR * cost, -cost, Row(k / s, (float(curl), float(zero)), float(total[k]))

    def best(curls, zeros) -> Row:
        return max((match(k, z) for k in curls for z in zeros), key=lambda q: q[:2])[2]

    a, b = C.ROW_GRID
    r = best(np.arange(C.ROW_CURLS[0], C.ROW_CURLS[1] + a / 2, a), middle + np.arange(-C.ROW_ZERO, C.ROW_ZERO + b / 2, b))
    c, d = C.ROW_FINE
    return best(r.curl[0] + np.arange(-2, 3) * c, r.curl[1] + np.arange(-2, 3) * d)


def whole_frames(row: Row, seen: tuple[float, float], fmt: FrameFormat) -> list[float]:
    """全体が写っているコマの中心。左から順。1つもなければ、写っている範囲の中央に最も近いコマ"""
    first = np.ceil((seen[0] - row.center) / fmt.pitch) - 1
    centers = row.center + fmt.pitch * np.arange(first, first + 2 + np.ceil((seen[1] - seen[0]) / fmt.pitch) + 1)
    missing = np.maximum(seen[0] - (centers - fmt.width / 2), centers + fmt.width / 2 - seen[1])
    found = centers[missing <= C.ROW_MISSING]
    if not len(found):
        found = centers[[int(np.argmin(np.abs(centers - (seen[0] + seen[1]) / 2)))]]
    return [float(c) for c in found]
