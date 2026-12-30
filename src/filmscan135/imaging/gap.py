"""コマとコマの間(設計書4.6、4.7)。像が薄くて縁が見えないコマの、位置を確かめ、縁を決めるのに使う。

間は必ず素抜けなので、その付近で最も明るい。コマの位置が誤っていると、間のはずの所に像の濃さが残る。
また、コマ送りが規則的なカメラでは間の幅が一定なので、隣のコマの縁からこのコマの縁が分かる。
計算の手順と値は参照実装と同じ。変えるときは設計書と参照実装も合わせること。
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..core.models import EdgeCurve, EdgeSource, FrameFormat
from . import constants as C
from .frame_finder import _S, _grid, _refine, _rows, _step

_NONE = -99.0  # 明るさを測れない所


def _lr_steps(strip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """左右の縁を精密に測るときの、段差と束の位置"""
    x = _rows(strip, C.LR_V, _S)
    return _step(x, round(C.REFINE_WINDOW * _S), 0), np.linspace(-1, 1, len(x))


def gap_widths(strip: np.ndarray, u0: float, seen: tuple[float, float], left: EdgeCurve, right: EdgeCurve,
               fmt: FrameFormat = C.FULL) -> tuple[float, ...]:
    """このコマの縁と、隣のコマの縁の間隔 [mm]。両方ともはっきり測れた側だけ。seen はフィルムの写っている範囲"""
    step, t = _lr_steps(strip)
    out = []
    for e, sign in ((left, -1), (right, 1)):
        if e.score < C.STRONG:
            continue
        n = _refine(-sign * step, e.mid + sign * fmt.gap_start, u0, t, C.GAP_RANGE, C.LR_TILT, C.LR_BOW)
        if n.score >= C.STRONG and seen[0] + C.GAP_ROOM < n.mid < seen[1] - C.GAP_ROOM:
            out.append(sign * (n.mid - e.mid))
    return tuple(out)


def roll_gap(widths: Sequence[float]) -> float | None:
    """間の幅の中央値。標本が足りないか、コマ送りが不規則で一定でなければ None"""
    if len(widths) < C.ROLL_MIN or np.subtract(*np.percentile(widths, [75, 25])) > C.GAP_IQR:
        return None
    return float(np.median(widths))


def refine_pair(strip: np.ndarray, u0: float, at: float, gap: float, sign: int) -> tuple[float, EdgeCurve]:
    """at の周りで、このコマの縁と、間の幅だけ離れた隣のコマの縁を、同時に当てはめる。(2つの縁の得点の和, 縁)

    sign: 右の縁なら +1、左の縁なら -1。どちらかの縁が見えなくても、もう一方から位置が決まる
    """
    step, t = _lr_steps(strip)
    offsets, wide = _grid(C.PAIR_RANGE, C.PAIR_STEP), _grid(C.PAIR_RANGE + C.PAIR_GAP_TOL, C.PAIR_STEP)
    tilts, bows = (x.ravel() for x in np.meshgrid(_grid(C.LR_TILT, C.PAIR_TILT_STEP), _grid(C.LR_BOW, C.PAIR_BOW_STEP)))
    curve = at - u0 + tilts[:, None] * t + bows[:, None] * (1 - t**2)  # (形, 束)

    def along(d, x, offsets):  # (形, 位置) ごとの段差の平均。頭打ちにした得点と、しないもの
        i = np.round((x[..., None] + offsets) * _S).astype(int)
        inside = (i >= 0) & (i < d.shape[1])
        d = np.where(inside, d[np.arange(len(d))[:, None], np.clip(i, 0, d.shape[1] - 1)], 0)
        c = np.clip(d, -C.EDGE_CAP, C.EDGE_CAP)
        return np.where(c < 0, C.BRIGHT_PENALTY * c, c).mean(1) / C.EDGE_CAP, d.mean(1)

    own, own_step = along(sign * step, curve, offsets)
    # 間の幅はコマごとに少し違うので、隣の縁は前後の最もよい所の得点を使う
    other, other_step = (sliding_window_view(q, len(wide) - len(offsets) + 1, axis=1).max(-1)
                         for q in along(-sign * step, curve + sign * gap, wide))
    pair = own + other
    k, i = np.unravel_index(np.argmax(np.where(pair >= pair.max() - C.EDGE_TIE, own_step + other_step, -np.inf)), pair.shape)
    edge = EdgeCurve(float(at + offsets[i]), float(tilts[k]), float(bows[k]), float(own[k, i]), EdgeSource.INFERRED)
    return float(pair.max()), edge


def is_disputed(strip: np.ndarray, u0: float, at: float, sign: int, e: EdgeCurve) -> bool:
    """refine_pair が at の周りで隣のコマの縁から決めた縁 e と違う所に、このコマ自身の縁らしい線があるか"""
    step, t = _lr_steps(strip)
    own = _refine(sign * step, at, u0, t, C.PAIR_RANGE, C.LR_TILT, C.LR_BOW)
    return own.score >= C.WEAK and abs(own.mid - e.mid) > C.PAIR_OWN_TOL + C.TIE


def darkness(strip: np.ndarray, u0: float, u1: float, seen: tuple[float, float], width: float,
             fmt: FrameFormat = C.FULL, around: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """コマの中心を少しずつ動かし、左右の縁のすぐ外が、付近の最も明るい所よりどれだけ暗いかを調べる。(中心, 暗さ)

    暗さは自然対数で、0 なら素抜け。左右のうち暗い方。どちらの側も写っていなければ nan。
    両隣(コマの側と隣のコマの側)のどちらよりも暗いときだけ数えるので、照明のむらやかぶりの傾きには影響されない
    """
    x = _rows(strip, C.COARSE_V, _S)
    n = x.shape[1]
    reach, smooth, core = (round(w * _S) for w in (C.CLEAR_REACH, C.CLEAR_SMOOTH, C.CLEAR_FAR - C.CLEAR_NEAR))
    total = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)

    def mean(w):  # [i, i+w) の平均
        return ((total[:, w:] - total[:, :-w]) / w).astype(np.float32)

    lo, hi = max(int((seen[0] - u0) * _S), 0), min(int((seen[1] - u0) * _S), n)
    bright = np.full((len(x), n + 2 * reach), _NONE, np.float32)  # 写っている範囲の外は数えない
    bright[:, reach + lo:reach + hi - smooth + 1] = mean(smooth)[:, lo:hi - smooth + 1]
    # [i, i+reach) の最大。範囲を広げた分、列の番号に reach を足して読む
    brightest = cv2.dilate(bright, np.ones((1, reach), np.uint8), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    inside = mean(core)
    t, row = np.linspace(-1, 1, len(x)), np.arange(len(x))[:, None]
    bends = np.round(_grid(C.CLEAR_BOW, C.CLEAR_BOW_STEP)[:, None] * (1 - t**2) * _S).astype(int)

    both = u0 + u1 if around is None else 2 * around
    centers = np.arange((both - fmt.pitch) / 2, (both + fmt.pitch) / 2 - C.CLEAR_STEP / 2, C.CLEAR_STEP)
    dark = np.full((2, len(centers)), np.nan)
    space, room = (round(w * _S) for w in (C.CLEAR_SPACE, C.CLEAR_ROOM))
    span = round((C.CLEAR_NEAR + C.CLEAR_FAR) * _S)  # 間とみなす幅。測る所の両側に、同じだけ余白を置く
    for d, sign in zip(dark, (-1, 1)):
        edge = (centers + sign * width / 2 - u0) * _S
        a = np.round(edge if sign > 0 else edge - span).astype(int)  # 間の左端
        ok = (a - space - room >= lo) & (a + span + space + room <= hi)
        if not ok.any():
            continue
        a = a[ok]
        start = a + round(C.CLEAR_NEAR * _S)
        level = np.minimum(brightest[:, a - space - smooth + 1], brightest[:, a + span + space + reach])
        d[ok] = np.min([np.clip(level - inside[row, start + b[:, None]], 0, C.EDGE_CAP).mean(0) for b in bends], 0)
    both = np.where(np.isnan(dark), -np.inf, dark).max(0)
    return centers, np.where(np.isfinite(both), both, np.nan)
