"""送り穴のないフィルム(ブローニー、4x5)の合成写真。位置は、写した式から分かる。寸法は目安で、実物では確かめていない"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LIGHT, BASE = 240.0, 150.0  # ライトボックスと、未露光部の明るさ
FILM = 61.5  # ブローニーのフィルムの幅 [mm]


@dataclass(frozen=True)
class Shot:
    """狙いのコマの中心が原点。長さは mm。フィルムの長手方向が写真の横"""

    w: float = 69.5
    h: float = 56.0
    sheet: bool = False  # 4x5。フィルムの外形は 127×102
    mask: float | None = None  # 黒い枠。コマからの距離
    angle: float = 1.0  # 写真の中での傾き [度]。90 で縦位置
    tilt: tuple[float, float] = (2.0, -1.5)  # カメラの傾き [度]
    shift: tuple[float, float] = (1.0, -1.0)
    size: tuple[int, int] = (1400, 1050)
    view: float = 1.35  # 写す幅。コマの長い辺に対する比
    seed: int = 0
    blank: bool = False  # 何も写っていないフィルム
    gap: float = 5.0
    clear: float = 0.0  # 像のない部分。コマの上からの割合
    fog: float = 0.0  # 光線漏れで黒くなった、フィルムの両側の縁の深さ [mm]
    bow: float = 0.0  # 強い反り。フィルムを横切る2辺の中央が、右へふくらむ量 [mm]

    @property
    def focal(self) -> float:
        return 26 / 43.27 * float(np.hypot(*self.size))

    def _matrix(self) -> np.ndarray:
        """フィルム [mm] → 写真 [px]"""
        a, x, y = np.radians((self.angle, *self.tilt))
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        R, f = Rx @ Ry @ Rz, self.focal
        upright = abs(self.angle) > 45
        wide, tall = (self.h, self.w) if upright else (self.w, self.h)
        need = max(wide, tall * self.size[0] / self.size[1]) * self.view
        K = np.array([[f, 0, (self.size[0] - 1) / 2], [0, f, (self.size[1] - 1) / 2], [0, 0, 1]])
        return K @ np.column_stack([R[:, 0], R[:, 1], (*self.shift, f * need / self.size[0])])

    def corners(self) -> np.ndarray:
        """正しい四隅 [px]。写真で見て、左上から時計回り"""
        w, h = self.w / 2, self.h / 2
        q = cv2.perspectiveTransform(np.array([[[-w, -h], [w, -h], [w, h], [-w, h]]]), self._matrix())[0]
        return np.roll(q, -int(np.argmin(q.sum(1))), 0)

    def render(self) -> np.ndarray:
        W, H = self.size
        x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        uv = cv2.perspectiveTransform(np.stack([x, y], -1).reshape(1, -1, 2), np.linalg.inv(self._matrix())).reshape(H, W, 2)
        u, v = uv[..., 0], uv[..., 1]
        px = self.size[0] / (self.view * max(self.w, self.h))  # およその px/mm

        def cover(w, h, u=u):  # 長方形の内側1、外側0
            return np.clip(0.5 - np.maximum(np.abs(u) - w / 2, np.abs(v) - h / 2) * px / 1.5, 0, 1)

        rng = np.random.default_rng(self.seed)
        noise = cv2.resize(rng.normal(0, 1, (14, 18)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        density = 0.7 + 0.18 * np.clip(noise, -2, 2)  # 像。どこも未露光部より濃い
        dark = np.zeros((H, W))
        for k in (0,) if self.sheet else (-1, 0, 1):
            if not self.blank:
                dark = np.maximum(dark, density * cover(self.w, self.h, u - k * (self.w + self.gap) - self.bow * (1 - (2 * v / self.h) ** 2)))
        if self.clear:
            dark = dark * (v > self.h * (self.clear - 0.5))
        if self.fog:
            depth = self.fog * (1 + 0.3 * np.sin(u / 4))  # 長手方向に、深さが変わる
            dark = dark + 2.0 * np.exp(-(np.maximum(FILM / 2 - np.abs(v), 0) / depth) ** 2)
        film = cover(127, 102) if self.sheet else cover(1e4, FILM)
        img = LIGHT * np.exp(-(np.log(LIGHT / BASE) + dark) * film)
        if self.mask is not None:
            img *= cover(self.w + 2 * self.mask, self.h + 2 * self.mask)
        return np.clip(img + rng.normal(0, 1.5, img.shape) + 0.5, 0, 255).astype(np.uint8)

    def write(self, path, exif: bool = True):
        """焦点距離の記録を付けた JPEG"""
        from PIL import Image
        im = Image.fromarray(self.render()).convert("RGB")
        e = Image.Exif()
        if exif:
            e.get_ifd(0x8769)[0xA405] = 26
        im.save(path, quality=95, exif=e)
        return path


SHEET = Shot(120.0, 95.0, sheet=True, seed=5)
