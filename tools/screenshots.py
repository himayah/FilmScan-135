"""README と docs/GUI設計書.md に載せる画面を撮る。アプリの見た目を変えたら、撮り直す。

    .venv\\Scripts\\python tools\\screenshots.py

写真はリポジトリに入れないので、絵を計算で描き、それをネガにして撮ったような写真を作って、本物のアプリで開く。
画面は docs/images/ に入る。ウィンドウは画面に出さず、本物の設定(%LOCALAPPDATA%)にも触らない。
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import synth  # noqa: E402

FOLDER = "海辺の町"  # 画面に出るフォルダの名前
FIRST = 101  # 最初の写真の番号
PHOTO = 2400, 1640  # 写真の大きさ [px]
SIZE = 1280, 800  # ウィンドウの大きさ
CELL = 190  # 全コマの1マスの幅
W, H = 1476, 994  # 絵の大きさ [px]。36.9×24.85mm を 40px/mm で

# ---------------------------------------------------------------- 絵を描く。0=黒、1=白


def noise(w: int, h: int, scale: float, seed: int, stretch: float = 1.0) -> np.ndarray:
    """雲や水面に使う、なめらかなむら。0〜1"""
    rng = np.random.default_rng(seed)
    out, total = np.zeros((h, w), np.float32), 0.0
    for k in range(5):
        s = scale / 2**k
        small = rng.random((max(2, int(h / s) + 2), max(2, int(w / (s * stretch)) + 2))).astype(np.float32)
        out += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) / 2**k
        total += 1 / 2**k
    return np.clip((out / total - 0.5) * 1.8 + 0.5, 0, 1)


def ramp(w: int, h: int, top: float, bottom: float) -> np.ndarray:
    return np.repeat(np.linspace(top, bottom, h, dtype=np.float32)[:, None], w, 1)


def poly(im: np.ndarray, points, value: float) -> None:
    cv2.fillPoly(im, [np.round(np.array(points, float) * 16).astype(np.int32)], float(value), cv2.LINE_AA, 4)


def rect(im: np.ndarray, x: float, y: float, w: float, h: float, value: float) -> None:
    poly(im, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], value)


def disk(im: np.ndarray, x: float, y: float, r: float, value: float, ry: float | None = None) -> None:
    cv2.ellipse(im, (round(x), round(y)), (round(r), round(ry or r)), 0, 0, 360, float(value), -1, cv2.LINE_AA)


def line(im: np.ndarray, a, b, value: float, width: int = 3) -> None:
    cv2.line(im, tuple(map(round, a)), tuple(map(round, b)), float(value), width, cv2.LINE_AA)


def sky(w: int, h: int, seed: int, top: float = 0.45, bottom: float = 0.8, clouds: float = 0.4) -> np.ndarray:
    n = noise(w, h, 260, seed, 2.2)
    return ramp(w, h, top, bottom) + clouds * np.clip(n - 0.5, 0, 1) * 1.6


def sea(im: np.ndarray, y: int, seed: int, far: float = 0.6, near: float = 0.25) -> None:
    h, w = im.shape[0] - y, im.shape[1]
    im[y:] = ramp(w, h, far, near) + 0.35 * (noise(w, h, 36, seed, 6) - 0.5)


def ridge(im: np.ndarray, y: float, height: float, seed: int, value: float, rough: float = 0.25) -> None:
    """山なみや丘。seed ごとに形が違う"""
    w = im.shape[1]
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, w)
    shape = sum(rng.uniform(0.4, 1) * rough**k * np.sin(2 * np.pi * (x * rng.uniform(0.8, 1.4) * 3**k + rng.random()))
                for k in range(4))
    top = y - height * (shape - shape.min()) / np.ptp(shape)
    poly(im, [(0, im.shape[0]), *zip(range(w), top), (w, im.shape[0])], value)


def textured(im: np.ndarray, y: int, seed: int, amount: float = 0.2) -> None:
    im[y:] += amount * (noise(im.shape[1], im.shape[0] - y, 24, seed, 2) - 0.5)


def leaves(im: np.ndarray, x: float, y: float, r: float, seed: int, dark: float = 0.12, light: float = 0.5) -> None:
    rng = np.random.default_rng(seed)
    for k in range(260):
        a, d = rng.uniform(0, 2 * np.pi), r * np.sqrt(rng.random())
        dx, dy = d * np.cos(a), 0.8 * d * np.sin(a)
        disk(im, x + dx, y + dy, rng.uniform(0.07, 0.17) * r, dark + (light - dark) * k / 260 * np.clip(0.5 - (dx + dy) / r, 0, 1))


def lighthouse() -> np.ndarray:
    im = sky(W, H, 1)
    sea(im, 640, 2)
    poly(im, [(760, H), (820, 760), (930, 660), (1180, 610), (W, 600), (W, H)], 0.28)
    textured(im, 600, 3, 0.18)
    poly(im, [(1030, 640), (1056, 260), (1144, 260), (1170, 640)], 0.95)
    for y in (330, 450, 560):
        k = (y - 260) / 380 * 26
        poly(im, [(1056 - k, y), (1144 + k, y), (1147 + k, y + 44), (1053 - k, y + 44)], 0.22)
    rect(im, 1040, 244, 120, 18, 0.2)
    rect(im, 1066, 184, 68, 60, 0.85)
    poly(im, [(1056, 186), (1100, 140), (1144, 186)], 0.15)
    rect(im, 1190, 560, 130, 74, 0.8)
    poly(im, [(1180, 562), (1255, 510), (1330, 562)], 0.25)
    return im


def sailboat() -> np.ndarray:
    im = sky(W, H, 11, 0.55, 0.9)
    ridge(im, 560, 90, 12, 0.5)
    sea(im, 560, 13, 0.7, 0.3)
    poly(im, [(700, 690), (700, 190), (960, 660)], 0.97)
    poly(im, [(680, 670), (680, 260), (500, 660)], 0.88)
    line(im, (690, 170), (690, 720), 0.15, 8)
    poly(im, [(470, 710), (980, 710), (900, 790), (540, 790)], 0.12)
    poly(im, [(540, 800), (900, 800), (780, 960), (620, 960)], 0.42)
    return im


def pier() -> np.ndarray:
    im = sky(W, H, 21, 0.35, 0.95, 0.55)
    sea(im, 480, 22, 0.8, 0.35)
    poly(im, [(705, 490), (771, 490), (1130, H), (346, H)], 0.6)
    for k in range(26):
        t = (k / 26) ** 2.2
        y = 490 + (H - 490) * t
        line(im, (705 - 359 * t, y), (771 + 359 * t, y), 0.25, max(1, round(7 * t)))
    for k in range(7):
        t = (k / 6.4) ** 2
        y, s = 490 + 440 * t, 14 + 150 * t
        for x in (705 - 359 * t * 0.88, 771 + 359 * t * 0.88):
            line(im, (x, y), (x, y - s), 0.1, max(2, round(20 * t + 2)))
    return im


def mountain() -> np.ndarray:
    im = sky(W, H, 31, 0.3, 0.75, 0.3)
    poly(im, [(180, 640), (700, 170), (1300, 640)], 0.35)
    poly(im, [(700, 170), (560, 297), (640, 330), (690, 290), (740, 370), (800, 300), (866, 300)], 0.97)
    poly(im, [(700, 170), (740, 370), (880, 640), (1300, 640)], 0.24)
    poly(im, [(700, 170), (720, 270), (800, 300), (866, 300)], 0.75)
    ridge(im, 650, 110, 32, 0.15, 0.4)
    im[640:] = np.clip(im[640:0:-1][: H - 640] * 0.8, 0, 1)
    im[640:] += 0.12 * (noise(W, H - 640, 30, 33, 9) - 0.5)
    return im


def lone_tree() -> np.ndarray:
    im = sky(W, H, 41, 0.5, 0.95, 0.5)
    ridge(im, 840, 130, 47, 0.45, 0.1)
    textured(im, 700, 43, 0.25)
    line(im, (900, 800), (900, 480), 0.1, 40)
    line(im, (900, 600), (800, 470), 0.1, 18)
    leaves(im, 890, 380, 270, 44)
    return im


def cottage() -> np.ndarray:
    im = sky(W, H, 51, 0.5, 0.85)
    ridge(im, 640, 160, 52, 0.4)
    rect(im, 0, 700, W, H, 0.5)
    textured(im, 640, 53, 0.3)
    rect(im, 440, 440, 560, 330, 0.9)
    poly(im, [(390, 450), (520, 270), (920, 270), (1050, 450)], 0.2)
    rect(im, 820, 210, 60, 110, 0.35)
    rect(im, 680, 580, 100, 190, 0.2)
    for x in (510, 850):
        rect(im, x, 530, 100, 100, 0.15)
        line(im, (x + 50, 530), (x + 50, 630), 0.9, 6)
        line(im, (x, 580), (x + 100, 580), 0.9, 6)
    leaves(im, 1210, 500, 170, 54)
    line(im, (1210, 600), (1210, 780), 0.1, 26)
    for x in range(20, W, 90):
        rect(im, x, 800, 26, 130, 0.97)
    for y in (830, 885):
        rect(im, 0, y, W, 16, 0.93)
    return im


def railway() -> np.ndarray:
    im = sky(W, H, 61, 0.55, 0.95, 0.35)
    ridge(im, 470, 130, 62, 0.35, 0.35)
    rect(im, 0, 460, W, H, 0.45)
    textured(im, 460, 63, 0.45)
    for k in range(22):
        t = ((k + 1) / 22) ** 2.4
        y = 462 + (H - 462) * t
        poly(im, [(738 - 640 * t, y), (738 + 640 * t, y), (738 + 650 * t, y + 36 * t), (738 - 650 * t, y + 36 * t)], 0.14)
    for s in (-1, 1):
        poly(im, [(738 + s, 460), (738 + s * 3, 460), (738 + s * 470, H), (738 + s * 430, H)], 0.95)
    for k in range(5):
        t = ((k + 1) / 5) ** 2
        x, y = 738 + 640 * t + 30, 460 + 330 * t
        line(im, (x, y), (x, y - 640 * t - 20), 0.1, max(2, round(22 * t)))
        line(im, (x - 80 * t, y - 560 * t - 16), (x + 80 * t, y - 560 * t - 16), 0.1, max(1, round(12 * t)))
    return im


def bridge() -> np.ndarray:
    im = sky(W, H, 71, 0.4, 0.9)
    ridge(im, 640, 120, 72, 0.55)
    sea(im, 640, 73, 0.65, 0.3)
    towers = 420, 1060
    for x in towers:
        rect(im, x - 16, 220, 32, 520, 0.15)
    x = np.arange(W)
    mid = (towers[0] + towers[1]) / 2
    cable = np.where((x > towers[0]) & (x < towers[1]), 230 + 300 * (1 - ((x - mid) / 320.0) ** 2),
                     np.where(x <= towers[0], 230 + 330 * (towers[0] - x) / 420, 230 + 330 * (x - towers[1]) / 420))
    for k in range(10, W, 32):
        line(im, (k, cable[k]), (k, 570), 0.3, 2)
    cv2.polylines(im, [np.stack([x, np.round(cable)], 1).astype(np.int32)], False, 0.12, 8, cv2.LINE_AA)
    rect(im, 0, 565, W, 24, 0.12)
    return im


def _tower() -> np.ndarray:
    """縦位置"""
    w, h = H, W
    im = sky(w, h, 81, 0.35, 0.85)
    rect(im, 360, 420, 270, h, 0.72)
    rect(im, 560, 420, 70, h, 0.5)
    poly(im, [(330, 425), (495, 130), (660, 425)], 0.18)
    line(im, (495, 60), (495, 140), 0.1, 8)
    disk(im, 480, 570, 88, 0.15)
    disk(im, 480, 570, 76, 0.97)
    line(im, (480, 570), (480, 512), 0.1, 9)
    line(im, (480, 570), (524, 592), 0.1, 9)
    for y in (760, 960):
        rect(im, 430, y, 90, 130, 0.14)
        disk(im, 475, y, 45, 0.14)
    rect(im, 0, 1180, 330, h, 0.55)
    poly(im, [(-40, 1190), (150, 1060), (360, 1190)], 0.2)
    rect(im, 680, 1130, 400, h, 0.8)
    poly(im, [(650, 1140), (840, 1010), (1030, 1140)], 0.25)
    for x in (70, 190, 740, 860):
        rect(im, x, 1250, 60, 90, 0.12)
    return im


def _flower() -> np.ndarray:
    """縦位置"""
    w, h = H, W
    im = 0.3 + 0.25 * noise(w, h, 420, 91)
    for x, y, r, stem in ((500, 480, 210, 40), (250, 860, 130, -30), (780, 900, 140, 20)):
        line(im, (x, y), (x + stem, h), 0.12, 20)
        for k in range(12):
            a = np.degrees(2 * np.pi * k / 12)
            c = (round(x + 0.62 * r * np.cos(np.radians(a))), round(y + 0.62 * r * np.sin(np.radians(a))))
            cv2.ellipse(im, c, (round(0.44 * r), round(0.17 * r)), a, 0, 360, 0.9 + 0.07 * (k % 2), -1, cv2.LINE_AA)
        disk(im, x, y, 0.27 * r, 0.2)
        disk(im, x - 0.05 * r, y - 0.05 * r, 0.17 * r, 0.42)
    poly(im, [(530, 1180), (760, 1060), (820, 1090), (700, 1200)], 0.5)
    poly(im, [(520, 1290), (330, 1150), (260, 1180), (380, 1290)], 0.45)
    return im


def tower() -> np.ndarray:
    return np.rot90(_tower()).copy()


def flower() -> np.ndarray:
    return np.rot90(_flower()).copy()


def cat() -> np.ndarray:
    im = 0.2 + 0.08 * noise(W, H, 300, 101)
    rect(im, 330, 80, 820, 700, 0.95)
    im[80:780, 330:1150] = sky(820, 700, 102, 0.75, 1.0, 0.2)
    ridge(im[80:780, 330:1150], 640, 120, 103, 0.65)
    for x in (330, 725, 1120):
        rect(im, x, 80, 30, 700, 0.5)
    rect(im, 330, 400, 820, 22, 0.5)
    rect(im, 270, 770, 940, 46, 0.62)
    disk(im, 900, 660, 105, 0.06, 130)
    disk(im, 860, 500, 72, 0.06)
    poly(im, [(796, 490), (800, 390), (850, 440)], 0.06)
    poly(im, [(870, 440), (920, 390), (926, 490)], 0.06)
    cv2.ellipse(im, (1040, 700), (90, 70), 0, -60, 150, 0.06, 26, cv2.LINE_AA)
    rect(im, 480, 640, 110, 130, 0.45)
    leaves(im, 535, 580, 95, 104, 0.15, 0.4)
    return im


def cafe() -> np.ndarray:
    im = 0.28 + 0.12 * noise(W, H, 50, 111, 14)
    im += ramp(W, H, 0.25, -0.05)
    disk(im, 700, 650, 430, 0.8, 190)
    disk(im, 700, 640, 330, 0.92, 140)
    poly(im, [(440, 380), (960, 380), (870, 670), (800, 715), (600, 715), (530, 670)], 0.96)
    cv2.ellipse(im, (980, 490), (95, 80), 0, -100, 110, 0.9, 32, cv2.LINE_AA)
    disk(im, 700, 380, 262, 0.85, 82)
    disk(im, 700, 388, 236, 0.12, 66)
    disk(im, 660, 380, 90, 0.35, 22)
    for k, x in enumerate((620, 710, 800)):
        y = np.arange(80, 300)
        p = np.stack([x + 22 * np.sin(y / 34 + k), y], 1).astype(np.int32)
        cv2.polylines(im, [p], False, 0.62, 12, cv2.LINE_AA)
    return cv2.GaussianBlur(im, (0, 0), 1.5)


def skyline() -> np.ndarray:
    im = sky(W, H, 121, 0.55, 0.95)
    rng = np.random.default_rng(122)
    for depth, (value, low, high) in enumerate(((0.62, 300, 520), (0.4, 420, 640), (0.2, 560, 740))):
        x = -20
        while x < W:
            w, y = int(rng.integers(80, 170)), int(rng.integers(low, high))
            rect(im, x, y, w, H, value + rng.uniform(-0.05, 0.05))
            for yy in range(y + 24, 860, 40):
                for xx in range(x + 14, x + w - 18, 28):
                    if rng.random() < 0.7:
                        rect(im, xx, yy, 12, 20, value + (0.28 if depth else 0.12))
            x += w + int(rng.integers(0, 24))
    sea(im, 850, 123, 0.55, 0.3)
    return im


def harbor_night() -> np.ndarray:
    """街の明かりと水面。ほとんどが黒く、コマの縁が写らない"""
    im = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(131)
    for x in range(330, 1130, 80):
        top = int(rng.integers(400, 580))
        for y in range(top, 640, 34):
            for xx in (x, x + 24, x + 48):
                if rng.random() < 0.6:
                    rect(im, xx, y, 12, 18, rng.uniform(0.5, 1.0))
        for k in range(9):
            rect(im, x + 10 + rng.uniform(-8, 8), 690 + 20 * k, rng.uniform(20, 46), 6, 0.5 - 0.05 * k)
    disk(im, 1010, 200, 58, 1.0)
    disk(im, 985, 185, 52, 0.0)
    return im + 0.5 * cv2.GaussianBlur(im, (0, 0), 12)


def cottage_night() -> np.ndarray:
    im = np.zeros((H, W), np.float32)
    for x in (520, 830):
        rect(im, x, 480, 120, 130, 0.95)
        line(im, (x + 60, 480), (x + 60, 610), 0.0, 8)
        line(im, (x, 545), (x + 120, 545), 0.0, 8)
        poly(im, [(x + 10, 760), (x + 110, 760), (x + 170, 860), (x - 50, 860)], 0.25)
    rng = np.random.default_rng(151)
    for _ in range(45):
        disk(im, rng.uniform(260, 1220), rng.uniform(90, 340), rng.uniform(1.5, 4), rng.uniform(0.5, 1))
    return im + 0.6 * cv2.GaussianBlur(im, (0, 0), 16)


def fireworks() -> np.ndarray:
    im = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(141)
    for x, y, r in ((560, 380, 230), (960, 300, 170), (850, 600, 120)):
        for k in range(40):
            a = 2 * np.pi * (k + rng.random() * 0.5) / 40
            q = np.array([(x + r * t * np.cos(a), y + r * t * np.sin(a) + 50 * t * t) for t in np.linspace(0.15, rng.uniform(0.8, 1), 16)])
            cv2.polylines(im, [q.astype(np.int32)], False, 0.9, 3, cv2.LINE_AA)
    return im + 0.7 * cv2.GaussianBlur(im, (0, 0), 9)


# ---------------------------------------------------------------- ネガにして、写真を撮る

# 絵、白い所の未露光部からの濃度、写真の置き方。並びはフィルムの順
Shot = tuple[Callable[[], np.ndarray], float, dict]
ROLL: list[Shot] = [
    (lighthouse, 1.0, dict(angle=0.8, offset_mm=(1.0, 0.5), tilt=(0.02, 0.01))),
    (sailboat, 1.0, dict(angle=-0.6, offset_mm=(-0.8, 0.3), tilt=(0.01, 0.03))),
    (pier, 0.9, dict(angle=0.3, offset_mm=(0.4, -0.4), tilt=(-0.02, 0.02))),
    (cottage, 1.0, dict(angle=1.2, offset_mm=(0.2, 0.2), tilt=(0.01, -0.02))),
    (tower, 1.0, dict(angle=-0.9, offset_mm=(-0.5, 0.0), tilt=(0.02, 0.02))),
    (mountain, 0.95, dict(angle=180.5, offset_mm=(0.6, 0.3), tilt=(0.02, 0.0))),  # 180度回して置いた
    (lone_tree, 1.0, dict(angle=0.5, offset_mm=(0.9, -0.2), tilt=(-0.01, 0.02))),
    (fireworks, 0.5, dict(angle=0.9, offset_mm=(-0.6, 0.2), tilt=(0.01, 0.01))),  # 夜の3コマは、縁が見えず要確認になる
    (harbor_night, 0.5, dict(angle=0.7, offset_mm=(1.2, 0.1), tilt=(0.02, 0.02))),
    (cottage_night, 0.5, dict(angle=-0.5, offset_mm=(0.4, 0.3), tilt=(0.01, 0.02))),
    (cat, 1.0, dict(angle=-0.4, offset_mm=(0.0, 0.4), tilt=(0.0, 0.02))),
    (cafe, 0.9, dict(angle=0.6, offset_mm=(-1.0, 0.0), tilt=(0.02, -0.01))),
    (flower, 1.0, dict(angle=-1.1, offset_mm=(0.3, 0.2), tilt=(0.01, 0.02))),
    (railway, 1.0, dict(angle=0.2, offset_mm=(0.7, -0.3), tilt=(-0.02, 0.01))),
    (bridge, 1.0, dict(angle=-0.7, offset_mm=(0.5, 0.0), tilt=(0.02, 0.02))),
    (skyline, 1.0, dict(angle=0.4, offset_mm=(-0.3, 0.3), tilt=(0.0, 0.03))),
]


def to_linear(g: np.ndarray) -> np.ndarray:
    g = g / 255
    return np.where(g <= 0.04045, g / 12.92, ((g + 0.055) / 1.055) ** 2.4)


def to_gray(x: np.ndarray) -> np.ndarray:
    return 255 * np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def photo(films: list[np.ndarray | None], place: dict, seed: int, holder: bool = False) -> np.ndarray:
    """前・自分・次のコマの濃度から、ライトボックスの上のネガの写真を作る(形は tests/synth.py と同じ)。

    holder: 送り穴を隠す黒いホルダーに、フィルムを挟んで撮る
    """
    s = synth.Scene(size=PHOTO, **place)
    w, h = s.size
    gx, gy = np.meshgrid(np.arange(0, w + 8, 8), np.arange(0, h + 8, 8))
    uv = s.truth.to_film(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gx.shape + (2,)).astype(np.float32)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32) / 8, np.arange(h, dtype=np.float32) / 8)
    u, v = (cv2.remap(uv[..., k], X, Y, cv2.INTER_LINEAR) for k in (0, 1))

    def cover(d: np.ndarray) -> np.ndarray:
        return np.clip(0.5 - d * s.ppm / 1.5, 0, 1)

    density = np.zeros((h, w), np.float32)
    top, bottom = s.frame_v
    for k, film in zip((-1, 0, 1), films):
        if film is None:
            continue
        c = u - s.frame_center - 38 * k
        x = (c / synth.FRAME_W + 0.5) * W - 0.5
        y = (v - top) / (bottom - top) * H - 0.5
        picture = cv2.remap(film, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        density += cover(synth._box(c, v - (top + bottom) / 2, synth.FRAME_W, bottom - top, 0.2)) * picture
    rng = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2)
    img = to_gray(to_linear(np.float32(synth.BASE)) * 10 ** -np.clip(density + 0.03 * grain * np.sqrt(density + 0.02), 0, None))
    i, lower = np.round(u / synth.PITCH), (v > synth.ROW_GAP / 2).astype(np.float32)
    hole = cover(synth._box(u - i * synth.PITCH, v - lower * synth.ROW_GAP, synth.HOLE_L, synth.HOLE_W, 0.5))
    outside = cover(np.minimum(v + synth.FILM_EDGE, synth.ROW_GAP + synth.FILM_EDGE - v))
    img = img + np.maximum(hole, outside) * (synth.BACKLIGHT - img)
    if holder:
        img = 14 + (img - 14) * cover(np.maximum(top - 0.15 - v, v - bottom - 0.15))
    img += rng.normal(0, 1.2, img.shape)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def write(path: Path, img: np.ndarray) -> None:
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(path)  # imwrite は、日本語を含む場所に書けない


def name(draw: Callable[[], np.ndarray]) -> str:
    return f"IMG_{FIRST + [d for d, _, _ in ROLL].index(draw):04d}.jpg"


def make_roll(folder: Path) -> None:
    folder.mkdir(parents=True)
    films = [None, *(np.clip(draw(), 0, 1).astype(np.float32) * depth for draw, depth, _ in ROLL), None]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda k: write(folder / name(ROLL[k][0]), photo(films[k:k + 3], ROLL[k][2], k)), range(len(ROLL))))


HOLDER = dict(angle=2.0, offset_mm=(0.5, 0.3), tilt=(0.03, 0.02))


def make_holder(folder: Path) -> None:
    folder.mkdir(parents=True)
    films = [np.clip(draw(), 0, 1).astype(np.float32) for draw in (lighthouse, sailboat, pier)]
    write(folder / "IMG_0201.jpg", photo(films, HOLDER, 0, holder=True))


# ---------------------------------------------------------------- 画面を撮る


def take(work: Path, out: Path) -> None:
    """start=開く前、grid=全コマ、overview=枠の合っているコマ、perforation=送り穴まで含める、before・after=枠を直す前と後、export=書き出し、corners=四隅を合わせる"""
    import gui_kit as g
    from PySide6.QtCore import QItemSelectionModel, Qt

    from filmscan135.app.batch import Workers

    def ready(w) -> None:
        g.settle(w)
        p = w.controller.pictures
        g.wait(lambda: not p._front_busy and not p._back_busy and all(map(p._thumb_current, w.controller.session.names)))
        g.pause(300)

    def shot(widget, title: str) -> None:
        path = out / f"{title}.png"
        assert widget.grab().save(str(path), "PNG", 0), path  # 0=いちばん小さく圧縮する
        print(f"{path}  {path.stat().st_size // 1024}KB")

    roll, holder = work / FOLDER, work / "ホルダー"
    make_roll(roll)
    make_holder(holder)
    out.mkdir(parents=True, exist_ok=True)

    w = g.open_window(Workers, size=SIZE)
    g.pause(300)
    shot(w, "start")

    w.open_folder(roll)
    ready(w)
    grid = w.grid.grid
    w.grid.size_slider.setValue(CELL)
    names = w.controller.session.names
    for draw in (tower, flower):  # 縦位置の2コマを選んで、右へ90°
        grid.setCurrentRow(names.index(name(draw)), QItemSelectionModel.SelectionFlag.Select)
    w.grid.turn[1].click()
    assert w.controller.session.turns(name(tower)) == 3
    ready(w)
    shot(w, "grid")

    w.open_frame(name(sailboat))
    ready(w)
    shot(w, "overview")
    w.controller.set_perforation(True)
    ready(w)
    shot(w, "perforation")
    w.controller.set_perforation(False)
    ready(w)

    w.open_frame(name(fireworks))  # 自動の判定が外れたコマ
    ready(w)
    before = w.controller.view().position
    shot(w, "before")
    true = 1.0  # 作った写真での、コマの中心
    assert abs(before - true) > 5, "枠が外れるはずのコマで、合っている"
    g.drag(w.frame.strip.viewport(), g.at(w, before, 14), g.at(w, true, 14))
    ready(w)
    after = w.controller.view().position
    assert abs(after - true) < 0.5, after
    shot(w, "after")
    g.key(w.frame.frames.list, Qt.Key.Key_Return)
    ready(w)

    w.controller.set_output(contact_sheet=True)
    dialog = w.export_dialog()
    dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    dialog.show()
    g.pause(300)
    shot(dialog, "export")
    dialog.reject()

    w.open_folder(holder)
    ready(w)
    w.open_frame("IMG_0201.jpg")
    s = synth.Scene(size=PHOTO, **HOLDER)
    a, b, (top, bottom) = s.frame_center - synth.FRAME_W / 2, s.frame_center + synth.FRAME_W / 2, s.frame_v
    w.controller.set_quad([tuple(map(float, q)) for q in s.truth.to_px([(a, top), (b, top), (b, bottom), (a, bottom)])])
    g.pause(1500)
    shot(w, "corners")
    w.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=OUT, help="画面を入れるフォルダ(既定は docs/images)")
    out = p.parse_args().out.resolve()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        # 最近使ったフォルダなど、本物の設定を読み書きしない
        os.environ["HOME" if sys.platform == "darwin" else "LOCALAPPDATA"] = str(Path(work) / "local")
        take(Path(work) / "写真", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
