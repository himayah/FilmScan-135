"""位置の分かっている合成フィルム写真を作る。

フィルム座標は、設計書3.1と同じ(孔の中心が (4.75·i, 0) と (4.75·i, 28.17))。
写像は「射影変換+なめらかなずれ」で、製品側の FilmMap とは別に持つ(同じ誤りを共有しないため)。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

PITCH, ROW_GAP, HOLE_W, HOLE_L = 4.75, 28.17, 2.80, 1.98
FILM_EDGE = 3.415  # 孔の中心からフィルムの端まで
BACKLIGHT, BASE = 245.0, 140.0  # ライトボックスと、未露光部の明るさ
FRAME_W, FRAME_T, FRAME_B = 36.9, 1.60, 26.45  # 像の寸法と上下辺


@dataclass(frozen=True)
class Scene:
    size: tuple[int, int] = (2400, 1800)  # 幅、高さ [px]
    ppm: float = 40.0
    angle: float = 0.0  # 写真の中での傾き [度]。90 で縦置き
    offset_mm: tuple[float, float] = (0.0, 0.0)  # 写真の中央に来る位置の、コマの中央からのずれ (u, v)
    tilt: tuple[float, float] = (0.0, 0.0)  # 台形の強さ。画面の端での倍率の変化
    curl_mm: float = 0.0  # 反り。フィルムの端の方で、長手方向にずれる量
    bow_mm: float = 0.0  # 反り。長手方向の中央と端での、幅方向のずれ
    hidden: tuple[tuple[int, int], ...] = ()  # 隠す孔 (i, 列)
    light: float = 0.0  # 照明の傾き。画面の左右の端での明るさの変化の割合
    noise: float = 2.0
    frame_center: float = 1.0  # コマの中心の u。前後のコマは 38mm おき
    frame_v: tuple[float, float] = (FRAME_T, FRAME_B)  # 上下辺の v
    picture: tuple[float, float] = (85.0, 30.0)  # 像の明るさと、模様の振れ幅
    pinch_mm: float = 0.0  # 左右の辺の弓なり。辺の中央が内側へ入る量
    clear_bands: tuple[tuple[float, float], ...] = ()  # 像の中の、未露光と同じ明るさの帯(コマの中心からの u)
    ends: tuple[float, float] = (-np.inf, np.inf)  # フィルムの切り口の u。外はライトボックスだけ
    frame_w: float = FRAME_W
    frame_pitch: float = 38.0
    base: float = BASE  # 未露光部の明るさ
    lift: float = 0.0  # 反り。写真の中央から遠いほど、中央の列が長手方向に大きく写る割合
    truth: "Truth" = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "truth", Truth(self))


class Truth:
    """フィルム座標と写真の画素の、正しい対応"""

    def __init__(self, s: Scene):
        a = np.radians(s.angle)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        w, h = s.size
        center = np.array([[1, 0, -s.offset_mm[0]], [0, 1, -(ROW_GAP / 2 + s.offset_mm[1])], [0, 0, 1.0]])
        persp = np.array([[1, 0, 0], [0, 1, 0], [s.tilt[0] / (w / 2), s.tilt[1] / (h / 2), 1]])
        place = np.array([[1, 0, (w - 1) / 2], [0, 1, (h - 1) / 2], [0, 0, 1.0]])
        self.H = place @ persp @ R @ np.diag([s.ppm, s.ppm, 1]) @ center
        self.Hi = np.linalg.inv(self.H)
        self.curl, self.bow = s.curl_mm, s.bow_mm
        self.lift, self.middle = s.lift, s.offset_mm[0]

    def _warp(self, uv):
        u, t = uv[:, 0] / 25, (uv[:, 1] - ROW_GAP / 2) / (ROW_GAP / 2)
        lifted = self.lift * (1 - t * t) * (uv[:, 0] - self.middle)
        return np.stack([uv[:, 0] + self.curl * u**3 * t + lifted, uv[:, 1] + self.bow * u * u], 1)

    def to_px(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        return cv2.perspectiveTransform(self._warp(uv)[None], self.H)[0]

    def to_film(self, px):
        q = cv2.perspectiveTransform(np.asarray(px, float).reshape(-1, 2)[None], self.Hi)[0]
        uv = q.copy()
        for _ in range(12):
            uv += q - self._warp(uv)
        return uv


def _box(x, y, w, h, r):
    """角の丸い長方形の、境界からの距離 [mm]。内側が負"""
    dx, dy = np.abs(x) - (w / 2 - r), np.abs(y) - (h / 2 - r)
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r


def render(s: Scene) -> np.ndarray:
    """符号化グレーの写真 (uint8)"""
    w, h = s.size
    step = 8  # 対応はなめらかなので、粗い格子で求めて線形補間で広げる
    gx, gy = np.meshgrid(np.arange(0, w + step, step), np.arange(0, h + step, step))
    uv = s.truth.to_film(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gx.shape + (2,)).astype(np.float32)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32) / step, np.arange(h, dtype=np.float32) / step)
    u, v = (cv2.remap(uv[..., k], X, Y, cv2.INTER_LINEAR) for k in (0, 1))

    def cover(d):  # 距離 → 内側1、外側0。境目は約1.5pxでぼかす
        return np.clip(0.5 - d * s.ppm / 1.5, 0, 1)

    img = np.full((h, w), s.base, np.float32)
    # 像: 未露光部より暗い、ゆるやかな模様
    c = (u - s.frame_center + s.frame_pitch / 2) % s.frame_pitch - s.frame_pitch / 2
    picture = s.picture[0] + s.picture[1] * np.sin(u * 0.9) * np.cos(v * 0.7)
    for a, b in s.clear_bands:
        picture[(c > a) & (c < b)] = s.base
    top, bottom = s.frame_v
    t = np.clip((2 * v - top - bottom) / (bottom - top), -1, 1)
    width = s.frame_w - 2 * s.pinch_mm * (1 - t * t)
    img += cover(_box(c, v - (top + bottom) / 2, width, bottom - top, 0.2)) * (picture - s.base)
    # 孔とフィルムの外は、ライトボックスがそのまま見える
    i = np.round(u / PITCH)
    row = (v > ROW_GAP / 2).astype(np.float32)
    hole = cover(_box(u - i * PITCH, v - row * ROW_GAP, HOLE_L, HOLE_W, 0.5))
    for hi, hr in s.hidden:
        hole[(i == hi) & (row == hr)] = 0
    outside = cover(np.minimum(np.minimum(v + FILM_EDGE, ROW_GAP + FILM_EDGE - v), np.minimum(u - s.ends[0], s.ends[1] - u)))
    img += np.maximum(hole, outside) * (BACKLIGHT - img)
    img *= 1 + s.light * np.linspace(-1, 1, w, dtype=np.float32)
    img += np.random.default_rng(0).normal(0, s.noise, img.shape).astype(np.float32)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def half_scene(**changes) -> Scene:
    """ハーフ判。写真の中央の左右に1コマずつ全体が写り、その外のコマは途中で切れる"""
    return Scene(**dict(dict(size=(1920, 1300), ppm=32.0, frame_center=9.5, frame_w=17.4, frame_pitch=19.0,
                             frame_v=(2.1, 26.3), lift=0.035), **changes))


def true_edges(s: Scene, to_film) -> dict[str, float]:
    """四辺の中央の正しい位置を、検出した座標系で返す。to_film は 写真の画素 → 検出した (u, v)。

    180度回した写真では u と v の向きが逆になるので、小さい方を左・上とする
    """
    c, (top, bottom), half = s.frame_center, s.frame_v, s.frame_w / 2 - s.pinch_mm
    mid = (top + bottom) / 2
    q = to_film(s.truth.to_px([(c - half, mid), (c + half, mid), (c, top), (c, bottom)]))
    (left, right), (top, bottom) = sorted(q[:2, 0]), sorted(q[2:, 1])
    return dict(left=left, right=right, top=top, bottom=bottom)


def visible_holes(s: Scene, margin_px: float = 0) -> list[tuple[int, int]]:
    """中心が写真に入っている孔 (i, 列)。隠した孔も含む"""
    ids = [(i, r) for i in range(-20, 21) for r in (0, 1)]
    q = s.truth.to_px([(i * PITCH, r * ROW_GAP) for i, r in ids])
    w, h = s.size
    ok = (q.min(1) >= margin_px) & (q[:, 0] <= w - 1 - margin_px) & (q[:, 1] <= h - 1 - margin_px)
    return [k for k, inside in zip(ids, ok) if inside]
