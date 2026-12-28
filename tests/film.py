"""写真を通さずに、フィルム座標の帯から FrameAnalysis を直接作る。判定の規則を速く細かく試すため。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from filmscan135.core.models import EdgeCurve, EdgeSource, FilmMap, FrameAnalysis, FrameBox, LatticeInfo
from filmscan135.imaging import constants as C
from filmscan135.imaging.film_end import cover_film_ends
from filmscan135.imaging.frame_finder import coarse, refine_lr, refine_tb
from filmscan135.imaging.gap import gap_widths
from filmscan135.imaging.lattice import film_to_px, wrap
from filmscan135.imaging.strip import V0, V1

PPM = 40
GOOD_LATTICE = LatticeInfo(24, 0.05, 0.01, 40.0, False, 0, 0.2)
BASE = np.log(140.0)  # 未露光部


@dataclass(frozen=True)
class Film:
    center: float = 1.0
    width: float = 36.9
    top: float = 1.60
    bottom: float = 26.45
    u: tuple[float, float] = (-29.0, 29.0)  # 写っている範囲
    left_step: float = 1.0  # 縁の強さ。1=像と未露光部の差そのまま、0=縁が見えない
    right_step: float = 1.0
    tb_step: float = 1.0
    neighbors: bool = True  # 前後のコマが写っている
    density: float = 0.12  # 像と未露光部の差(自然対数)。0.12 を超えると、縁の得点が頭打ちになる
    wave: float = 0.0  # 斜めの濃淡の振れ幅(density に対する比)。一様な像では、間とほかの所の区別がつかない
    clear: tuple[tuple[float, float], ...] = ()  # 像の中の、未露光と同じ明るさの帯(u の範囲)
    halation: float = 0.0  # 送り穴の横だけ、像の縁が明るくにじむ量
    light: float | None = None  # 透過光と未露光部の差。指定すると、送り穴と切り口の外が明るくなる
    ends: tuple[float, float] = (-np.inf, np.inf)  # 切り口の位置(コマの高さの中央で)
    slant: float = 0.0  # 切り口の傾き。コマの上下の端で、中央からずれる量
    lit: float = np.inf  # ライトボックスの端。切り口からこれより離れると暗い
    lit_slant: float = 0.0  # ライトボックスの端の、切り口に対する傾き。コマの上下の端で、中央からずれる量


def _ramp(d, step):
    """縁の内側(d>0)が 1。step が小さいと、縁の近くで像がだんだん薄くなって段差がなくなる"""
    near = np.clip(d * 40, 0, 1) * step
    return np.maximum(near, np.clip(d / 6, 0, 1)) * (d > 0)


def ln_strip(f: Film) -> np.ndarray:
    u = f.u[0] + (np.arange(round((f.u[1] - f.u[0]) * PPM)) + 0.5) / PPM
    v = V0 + (np.arange(round((V1 - V0) * PPM)) + 0.5) / PPM
    along = np.zeros_like(u)
    for k in (-1, 0, 1) if f.neighbors else (0,):
        c = f.center + k * C.FRAME_PITCH
        a = _ramp(u - (c - f.width / 2), f.left_step)
        b = _ramp(c + f.width / 2 - u, f.right_step)
        along = np.maximum(along, a * b)
    for a, b in f.clear:
        along[(u > a) & (u < b)] = 0
    across = _ramp(v - f.top, f.tb_step) * _ramp(f.bottom - v, f.tb_step)
    noise = np.random.default_rng(0).normal(0, 0.01, (len(v), len(u)))
    tone = 1 + f.wave * np.sin(2 * np.pi * (u / 2 + v[:, None] / 5))
    picture = f.density * tone * across[:, None] * along
    if f.halation:  # 送り穴の横では、縁の内側0.2mmまで光がにじんで像が隠れる
        blurred = (np.abs(v - f.top) < 0.2) | (np.abs(v - f.bottom) < 0.2)
        picture[blurred[:, None] & (np.abs(wrap(u)) < 1.25)] = -f.halation
    ln = BASE - picture
    if f.light is not None:
        hole = np.abs(wrap(u)) < C.HOLE_L / 2
        for row in (0, C.ROW_GAP):
            ln[np.ix_(np.abs(v - row) < C.HOLE_W / 2, hole)] = BASE + f.light
        shift = f.slant * (v - 14.1) / 11.7
        for sign, end in zip((-1, 1), f.ends):
            out = sign * (u[None] - end - shift[:, None])  # 切り口から外への距離
            ln[(out > -0.12) & (out <= 0)] -= 0.1  # 断面の影
            ln[out > 0] = BASE + f.light
            ln[out - sign * f.lit_slant * (v[:, None] - 14.1) / 11.7 > f.lit] = np.log(20.0)
    return (ln + noise).astype(np.float32)


def film_map(origin_px=(1500.0, 200.0)) -> FilmMap:
    x, y = origin_px
    return FilmMap(np.array([[PPM, 0, x], [0, PPM, y], [0, 0, 1.0]]), None, (-np.inf, np.inf))


def analysis(f: Film, name: str = "a.png", lattice: LatticeInfo = GOOD_LATTICE,
             strip: np.ndarray | None = None) -> FrameAnalysis:
    """strip: ln_strip(f) に手を加えた帯を使うとき"""
    strip, film, film_mid = cover_film_ends(ln_strip(f) if strip is None else strip, f.u[0], f.u)
    c = coarse(strip, *f.u)
    left, right = refine_lr(strip, f.u[0], c.center, c.width)
    top, bottom = refine_tb(strip, f.u[0], left.mid, right.mid, C.FRAME_TOP, C.FRAME_BOTTOM, C.TB_RANGE_SOLO)
    seen = max(f.u[0], film[0]), min(f.u[1], film[1])
    return FrameAnalysis(name, Path(name), (3000, 1500), film_map(), lattice, *f.u, f.u, strip.astype(np.float16),
                         c.center, c.margin, FrameBox(left, right, top, bottom), film=film, film_mid=film_mid,
                         gaps=gap_widths(strip, f.u[0], seen, left, right))


def solo(name: str, center: float, top: float = 1.60, bottom: float = 26.45, width: float = 36.9,
         score: float = 0.9, tb_score: float = 0.9, margin: float = 1.0, turned: bool = False,
         lattice: LatticeInfo = GOOD_LATTICE) -> FrameAnalysis:
    """単独判定の結果だけを持つ。ロール値の計算用。turned は、同じコマを180度回して置いたもの"""
    if turned:
        center, top, bottom = -center, C.ROW_GAP - bottom, C.ROW_GAP - top

    def edge(pos, s):
        return EdgeCurve(pos, 0.0, 0.0, s, EdgeSource.MEASURED)

    box = FrameBox(edge(center - width / 2, score), edge(center + width / 2, score),
                   edge(top, tb_score), edge(bottom, tb_score))
    return FrameAnalysis(name, Path(name), (3000, 1500), film_map(), lattice, -29.0, 29.0, (-29.0, 29.0), None,
                         center, margin, box)


def failed(name: str) -> FrameAnalysis:
    return FrameAnalysis(name, Path(name), None, None, None, None, None, None, None, None, None, None, "失敗")


def u_to_px(m: FilmMap, u: float) -> tuple[float, float]:
    """長手方向の位置 u の、フィルムの中央での画素"""
    x, y = film_to_px(m, [[u, C.ROW_GAP / 2]])[0]
    return float(x), float(y)
