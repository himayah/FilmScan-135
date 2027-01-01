"""フィルム座標にまっすぐ展開した帯と、写っている範囲(設計書4.3)、切り出す位置(4.8)。"""

from __future__ import annotations

import cv2
import numpy as np

from ..core.models import DisplayStrip, FilmMap, FrameAnalysis, FrameBox
from . import constants as C
from .lattice import film_to_px, resample

V0, V1 = -C.STRIP_MARGIN, C.ROW_GAP + C.STRIP_MARGIN  # 帯の幅方向の範囲

# 切り出す範囲。False=画像の部分だけ、True=送り穴まで、数=四辺から外へ広げる幅(送り穴のないフィルム)
Rim = bool | float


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


def spread(x: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """GRID_STEP ごとに計算したなめらかな量を、nx×ny の全画素へ広げる"""
    i, j = np.meshgrid(np.arange(nx, dtype=np.float32) / C.GRID_STEP, np.arange(ny, dtype=np.float32) / C.GRID_STEP)
    return cv2.remap(x.astype(np.float32), i, j, cv2.INTER_LINEAR)


def v_range(a: FrameAnalysis) -> tuple[float, float]:
    """帯の幅方向の範囲"""
    return a.place.v if a.place else (V0, V1)


def rim(a: FrameAnalysis | None, perforation: bool) -> Rim:
    """「送り穴(フィルムの縁)まで含める」の設定での、切り出す範囲"""
    return a.place.rim if perforation and a is not None and a.place else perforation


def display_grid(m: FilmMap, u0: float, u1: float, v: tuple[float, float] = (V0, V1)) -> tuple[np.ndarray, np.ndarray]:
    """DisplayStrip の各画素が読む元画像の位置 (x, y)。検出用の帯(resample)は全画素で計算するが、こちらは GRID_STEP
    ごとに計算して広げる。差は、写っている範囲で最大0.25px"""
    nu, nv = round((u1 - u0) * C.STRIP_PPM), round((v[1] - v[0]) * C.STRIP_PPM)
    u, v = np.meshgrid(*(a + (np.arange(0, n + C.GRID_STEP, C.GRID_STEP) + 0.5) / C.STRIP_PPM for a, n in ((u0, nu), (v[0], nv))))
    q = film_to_px(m, np.stack([u.ravel(), v.ravel()], 1)).reshape(*u.shape, 2)
    return spread(q[..., 0], nu, nv), spread(q[..., 1], nu, nv)


def _strip_px(d: DisplayStrip, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(u, v) の、帯の中の画素の位置"""
    return ((u - d.u0) * d.ppm - 0.5).astype(np.float32), ((v - d.v0) * d.ppm - 0.5).astype(np.float32)


def read_strip(d: DisplayStrip, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """帯の (u, v) の明るさ。写真の外は OUTSIDE"""
    return cv2.remap(d.ln_lum.astype(np.float32, copy=False), *_strip_px(d, u, v), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=C.OUTSIDE)


def off_photo(d: DisplayStrip, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(u, v) の明るさが、写真の外か、外との境目にかかる画素。

    境目の値は、帯を作るときと読むときの補間で OUTSIDE と混ざり、とても濃い像(白)に見える。混ざった値は
    OUTSIDE_BELOW では分からないので、外を1画素広げてから、同じ位置を読む
    """
    outside = cv2.dilate((d.ln_lum < C.OUTSIDE_BELOW).view(np.uint8) * 255, np.ones((3, 3), np.uint8))
    return cv2.remap(outside, *_strip_px(d, u, v), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255) > 0


def cut_size(box: FrameBox, perforation: Rim) -> tuple[float, float]:
    """切り出す範囲の幅と高さ [mm]。四隅で決める。辺の中央は反りで伸び縮みして見える"""
    width = box.right.pos - box.left.pos - 2 * C.INSET
    if type(perforation) is float:
        return box.right.pos - box.left.pos + 2 * perforation, box.bottom.pos - box.top.pos + 2 * perforation
    return width, C.ROW_GAP + 2 * C.EDGE if perforation else box.bottom.pos - box.top.pos - 2 * C.INSET


def frame_uv(box: FrameBox, nx: int, ny: int, step: int = 1, perforation: Rim = False) -> tuple[np.ndarray, np.ndarray]:
    """nx×ny の出力の各画素が読む (u, v)。step ごとに求める(右端と下端は、出力の少し外まで)。

    四辺の曲線の間を補間するので、反りによる弓なりも伸びる。perforation では、上下を直線で切り、
    左右の辺は上下辺より外側で端の値をそのまま使う。幅を渡すと、四辺とも直線で、その幅だけ外側を切る
    """
    a = (np.arange(0, nx + step, step) + 0.5) / nx
    b = (np.arange(0, ny + step, step) + 0.5) / ny
    a, b = np.meshgrid(a, b)
    if type(perforation) is float:
        width, height = cut_size(box, perforation)
        return box.left.pos - perforation + width * a, box.top.pos - perforation + height * b
    if perforation:
        v = -C.EDGE + (C.ROW_GAP + 2 * C.EDGE) * b
        top, bottom = box.top.pos, box.bottom.pos
        t = np.clip((2 * v - top - bottom) / (bottom - top), -1, 1)
    else:
        t = 2 * b - 1
        s = 2 * a - 1
        top, bottom = box.top.at(s) + C.INSET, box.bottom.at(s) - C.INSET
        v = top + (bottom - top) * b
    left, right = box.left.at(t) + C.INSET, box.right.at(t) - C.INSET
    return left + (right - left) * a, v
