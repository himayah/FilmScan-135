"""切り出しと描画: 書き出し用の画像、画面用のプレビュー、裏返しと回転(設計書4.8〜4.10)。

render_* の戻り値は float32、0〜1、回転する前のポジ。finish は最後に1回だけ呼ぶ。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..core.exceptions import RenderError
from ..core.models import DisplayStrip, FrameAnalysis, FrameBox, FrameDecision, ToneParams, ToneSettings
from . import constants as C
from .lattice import film_to_px
from .loader import load_image
from .strip import V0, Rim, cut_size, display_grid, frame_uv, off_photo, read_strip, rim, spread, v_range
from .tone import LN10, apply_tone, base_level, density_range, linear_luminance, measure_tone


def load_linear(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """8bit RGB と、線形輝度"""
    rgb, luma = load_image(path)
    return rgb, linear_luminance(rgb, luma)


# ---------------------------------------------------------------- 帯


def make_display_strip(path: Path, a: FrameAnalysis) -> DisplayStrip:
    """階調の決定とプレビューに使う帯。設定によらない"""
    rgb, lin = load_linear(path)
    q = display_grid(a.map, a.u0, a.u1, v_range(a))
    negative = cv2.remap(rgb, *q, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return _strip(a, _ln_strip(lin, q), negative)


def _strip(a: FrameAnalysis, ln_lum: np.ndarray, negative: np.ndarray) -> DisplayStrip:
    return DisplayStrip(a.u0, ln_lum, negative, a.film, v0=v_range(a)[0], map=a.map, holes=a.place is None)


def _ln_strip(lin: np.ndarray, q: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return cv2.remap(np.log(lin), *q, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=C.OUTSIDE)


def shrink_strip(d: DisplayStrip) -> DisplayStrip:
    """サムネイルを描き直すために残しておく帯。縦横 1/THUMB_SHRINK、float16、ネガの表示はなし。1枚約1.8MB"""
    k = C.THUMB_SHRINK
    h, w = (n // k for n in d.ln_lum.shape)
    x = d.ln_lum[:h * k, :w * k]
    small = cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    outside = cv2.resize((x < C.OUTSIDE_BELOW).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    small[outside > 0] = C.OUTSIDE  # 写真の外と平均すると、とても濃い像に見えてしまう
    return replace(d, ln_lum=small.astype(np.float16), rgb=np.empty((0, 0, 3), np.uint8), ppm=d.ppm / k)


# ---------------------------------------------------------------- 描画


def _output(box: FrameBox, ppm: float, perforation: Rim) -> tuple[int, int, np.ndarray, np.ndarray]:
    """出力の寸法 [px] と、GRID_STEP ごとの (u, v)"""
    width, height = cut_size(box, perforation)
    nx, ny = int(round(width * ppm)), int(round(height * ppm))
    return nx, ny, *frame_uv(box, nx, ny, C.GRID_STEP, perforation)


def render_export(path: Path, a: FrameAnalysis, box: FrameBox, t: ToneSettings, perforation: bool) -> np.ndarray:
    """帯 → 階調の決定 → render_full を、元画像を1回だけ読んで行う。結果は別々に呼んだときと同じ"""
    lin = load_linear(path)[1]
    q = display_grid(a.map, a.u0, a.u1, v_range(a))
    d = _strip(a, _ln_strip(lin, q), np.empty((0, 0, 3), np.uint8))  # ネガの表示は要らない
    del q
    return render_full(lin, a, box, measure_tone(d, box), t, perforation)


def render_full(lin: np.ndarray, a: FrameAnalysis, box: FrameBox, p: ToneParams, t: ToneSettings,
                perforation: bool) -> np.ndarray:
    """書き出し用のポジ。元画像と同じ解像度。lin は元画像の線形輝度"""
    nx, ny, u, v = _output(box, a.resolution, rim(a, perforation))
    q = film_to_px(a.map, np.stack([u.ravel(), v.ravel()], 1)).reshape(*u.shape, 2)
    x, y = spread(q[..., 0], nx, ny), spread(q[..., 1], nx, ny)
    f = cv2.remap(lin, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    density = (spread(base_level(p, u, v), nx, ny) - np.log(np.maximum(f, C.LUM_MIN))) / LN10
    out = apply_tone(density, p, t, perforation)
    h, w = lin.shape
    out[(x < 0) | (y < 0) | (x > w - 1) | (y > h - 1)] = 0  # 写真の外は黒
    return out


def render_preview(d: DisplayStrip, box: FrameBox, p: ToneParams, t: ToneSettings, perforation: Rim,
                   long_side: int) -> np.ndarray:
    """画面用のポジ。long_side は、画像の部分の長辺。元画像を読まない。粒子が荒れて見えないよう、整数倍で作ってから平均して縮める"""
    longer = max(box.right.pos - box.left.pos, box.bottom.pos - box.top.pos)  # ハーフ判では、幅方向の方が長い
    k = max(1, int(np.ceil(longer * d.ppm / long_side)))
    nx, ny, u, v = _output(box, long_side * k / longer, perforation)
    at = spread(u, nx, ny), spread(v, nx, ny)
    out = apply_tone((spread(base_level(p, u, v), nx, ny) - read_strip(d, *at)) / LN10, p, t, bool(perforation))
    out[off_photo(d, *at)] = 0
    return cv2.resize(out, (nx // k, ny // k), interpolation=cv2.INTER_AREA)


def rough_positive(a: FrameAnalysis, long_side: int) -> np.ndarray | None:
    """解析が終わるまでの間に見せる、仮のポジ。検出用の帯から作るので速いが、階調は仕上がりと違う。帯か枠がなければ None"""
    if a.strip is None or a.box0 is None:
        return None
    b = a.box0
    if a.place is not None:
        return _rough_quad(a, long_side)
    x0, x1 = (int(round((e.pos - a.u0) * C.STRIP_PPM)) for e in (b.left, b.right))
    y0, y1 = (int(round((e.pos - V0) * C.STRIP_PPM)) for e in (b.top, b.bottom))
    x = a.strip[max(y0, 0):y1, max(x0, 0):x1].astype(np.float32)
    if not x.size:
        return None
    k = long_side / max(x.shape)
    return _rough_tone(cv2.resize(x, (max(1, round(x.shape[1] * k)), max(1, round(x.shape[0] * k))), interpolation=cv2.INTER_AREA))


def _rough_quad(a: FrameAnalysis, long_side: int) -> np.ndarray:
    """送り穴のないフィルム。a.strip は写真全体なので、四角形の中だけを展開する"""
    width, height = a.box0.right.pos - a.box0.left.pos, a.box0.bottom.pos - a.box0.top.pos
    k = long_side / max(width, height)
    w, h = max(1, round(width * k)), max(1, round(height * k))
    small = a.strip.shape[1] / a.size[0]
    q = ((np.array(a.place.quad_px) + 0.5) * small - 0.5).astype(np.float32)
    corners = np.array([[0, 0], [3 * w, 0], [3 * w, 3 * h], [0, 3 * h]], np.float32)  # 粒子が荒れて見えないよう、大きく作って縮める
    x = cv2.warpPerspective(a.strip, cv2.getPerspectiveTransform(q, corners), (3 * w, 3 * h))
    return _rough_tone(np.log(np.maximum(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32), C.GRAY_MIN)))


def _rough_tone(x: np.ndarray) -> np.ndarray:
    dark, light = np.percentile(x, (1, 99))
    return np.clip((light - x) / max(light - dark, 0.1), 0, 1)


def outside_photo(a: FrameAnalysis, box: FrameBox, perforation: bool) -> bool:
    """切り出す範囲の一部が、写真に写っていない(仕上がりでは黒になる)"""
    u, v = frame_uv(box, 8, 8, 1, rim(a, perforation))
    q = film_to_px(a.map, np.stack([u.ravel(), v.ravel()], 1))
    return bool((q < 0).any() or (q > np.array(a.size) - 1).any())


# ---------------------------------------------------------------- 四隅の指定


def valid_quad(quad_px: Sequence[tuple[float, float]]) -> bool:
    """四隅が、見た目の時計回りに並んだ、ねじれのない(どの内角も180度未満の)四角形か"""
    q = np.asarray(quad_px, float)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        return False
    e = np.roll(q, -1, 0) - q
    n = np.roll(e, -1, 0)
    return bool((e[:, 0] * n[:, 1] - e[:, 1] * n[:, 0] > 0).all())


def render_quad(path: Path, quad_px: Sequence[tuple[float, float]], t: ToneSettings, scale: float = 1.0,
                aspect: float = C.FULL.quad_aspect) -> np.ndarray:
    """送り穴が見つからないコマ。元画像の座標の四隅(見た目の左上から時計回り)で切り出す。

    反りと照明の補正はない。aspect は高さ/幅で、1より小さければ横長、大きければ縦長に切り出す。scale<1 は画面用。階調を変えないため、元の解像度で作ってから縮める
    """
    if not valid_quad(quad_px):
        raise RenderError(f"四隅がねじれている: {quad_px}")
    q = np.array(quad_px, np.float32)
    side = np.hypot(*(np.roll(q, -1, 0) - q).T)  # 上、右、下、左
    if (side[1] + side[3] > side[0] + side[2]) != (aspect > 1):  # 縦横が逆なら、始点を1つずらしてそろえる
        q, side = np.roll(q, 1, 0), np.roll(side, 1)
    w = max(2, int(round((side[0] + side[2]) / 2)))
    h = max(2, int(round(w * aspect)))
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    f = cv2.warpPerspective(load_linear(path)[1], cv2.getPerspectiveTransform(q, corners), (w, h),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ln = np.log(np.maximum(f, C.LUM_MIN))
    flat = float(np.log(np.percentile(f, C.FLAT_TOP)))
    density = (flat - ln) / LN10
    out = apply_tone(density, ToneParams(None, 0.0, 0.0, flat, *density_range(density)), t)
    if scale < 1:
        size = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
    return out


# ---------------------------------------------------------------- 裏返しと回転


def auto_turns(auto: FrameDecision | None) -> int:
    """自動の回転。反時計回り90度の回数。auto には、手動の位置を除いた自動判定を渡す(4.10)"""
    return 2 if auto is not None and auto.turned else 0


def finish(img: np.ndarray, mirror: bool, quarter_turns: int) -> np.ndarray:
    """裏返し(左右反転)→ 反時計回りに90度 × quarter_turns"""
    return np.ascontiguousarray(np.rot90(img[:, ::-1] if mirror else img, quarter_turns))
