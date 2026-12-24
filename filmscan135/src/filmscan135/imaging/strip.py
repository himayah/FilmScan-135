"""フィルム座標にまっすぐ展開した帯と、写っている範囲(設計書4.3)。"""

from __future__ import annotations

import numpy as np

from ..core.models import FilmMap
from . import constants as C
from .lattice import film_to_px, resample

V0, V1 = -C.STRIP_MARGIN, C.ROW_GAP + C.STRIP_MARGIN  # 帯の幅方向の範囲


def _along(m: FilmMap, v: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """幅方向の位置 v の線上で、長手方向の位置 [mm] と、その画素"""
    u = np.arange(-C.U_LIMIT, C.U_LIMIT, step)
    return u, film_to_px(m, np.stack([u, np.full_like(u, v)], 1))


def u_range(m: FilmMap, shape: tuple[int, ...]) -> tuple[float, float]:
    """写っている長手方向の範囲。コマの高さの中央で測り、1mm単位で外側に丸める"""
    u, q = _along(m, C.ROW_GAP / 2, 0.25)
    u = u[(q > 0).all(1) & (q < (shape[1], shape[0])).all(1)]
    return float(np.floor(u.min())), float(np.ceil(u.max()))


def visible_range(m: FilmMap, shape: tuple[int, ...]) -> tuple[float, float]:
    """コマの高さ全体が写っている長手方向の範囲。縁がこの外にあれば、その縁は写っていない"""
    lo, hi = [], []
    for v in np.linspace(C.FRAME_TOP, C.FRAME_BOTTOM, 5):
        u, q = _along(m, v, 0.05)
        u = u[(q >= 0).all(1) & (q <= (shape[1] - 1, shape[0] - 1)).all(1)]
        lo.append(u.min())
        hi.append(u.max())
    return float(max(lo)), float(min(hi))


def detection_strip(gray: np.ndarray, m: FilmMap, u0: float, u1: float) -> np.ndarray:
    """検出用の帯。符号化グレーの自然対数 float32、40px/mm。写真の外は ln(3)"""
    p = resample(gray, m, u0, u1, V0, V1, C.STRIP_PPM)
    return np.log(np.maximum(p.astype(np.float32), C.GRAY_MIN))
