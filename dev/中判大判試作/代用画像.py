"""135の写真から、穴のないフィルムの代わりの画像を作る(中判大判検討.md の段階0)。

光: 送り穴を周りの素抜けで埋める。フィルムの外は写っているまま
枠: そのうえで、コマより 1.2〜2.2mm 外を黒く塗る(黒いマスクの代わり)
続き: 光の左右の隣のコマを素抜けで置き換える(隣のコマが写っていないか、間が広いフィルムの代わり)
端: 光のフィルムを、コマの上下の辺の 1.15 / 1.6 外で切り、その先を外の光で塗る(フィルムの端が近いブローニーの代わり)

使い方: python 代用画像.py 基準.pickleのフォルダ。同時に動かす数は環境変数 WORKERS(空きメモリ20GBで、18では足りず、6では通った)
"""

from __future__ import annotations

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HOLE_U = 0.99 + 0.36  # 埋める範囲。孔の中心から長手方向に。孔の周りのにじみを含む
HOLE_V = (1.40 + 0.30, 1.40 + 0.12)  # 同じく幅方向に、フィルムの外側 / コマの側。コマの縁(孔の中心から1.6mm)にはかけない
MASK_OUT = (1.2, 2.2)  # 黒い枠の、コマの縁からの距離 [mm]
CUTS = {"edge115": 1.15, "edge160": 1.6}  # 切り口の、コマの上下の辺からの距離。短辺24に対する値で、順に短辺56mmと41.5mm(6x4.5)の、約2.7mmに当たる
KINDS = ("light", "mask", "blank", *CUTS)


def _uv(m, shape):
    """全画素のフィルム座標。16画素ごとに計算して広げる"""
    from filmscan135.imaging.lattice import px_to_film
    h, w = shape
    s = 16
    x, y = np.meshgrid(np.arange(0, w + s, s, float), np.arange(0, h + s, s, float))
    uv = px_to_film(m, np.stack([x.ravel(), y.ravel()], 1)).reshape(*x.shape, 2).astype(np.float32)
    i, j = np.meshgrid(np.arange(w, dtype=np.float32) / s, np.arange(h, dtype=np.float32) / s)
    return cv2.remap(uv[..., 0], i, j, 1), cv2.remap(uv[..., 1], i, j, 1)


def _read(img, m, u, v):
    from filmscan135.imaging.lattice import film_to_px
    n = len(u)
    q = film_to_px(m, np.stack([u, v], 1)).astype(np.float32)
    q = np.pad(q, ((0, -n % 1000), (0, 0)), "edge").reshape(-1, 1000, 2)  # remap は1行が長いと動かない
    return cv2.remap(img, q[..., 0], q[..., 1], 1, borderMode=cv2.BORDER_REPLICATE).ravel()[:n].astype(np.float32)


def fill_holes(gray, m, U, V):
    """孔の両脇のフィルムを折り返して写し、左右を混ぜる。粒子と明るさのむらが残る"""
    from filmscan135.imaging.lattice import wrap
    from filmscan135.imaging.constants import ROW_GAP
    out = gray.copy()
    du = wrap(U)
    for row, sign in ((0.0, 1), (ROW_GAP, -1)):
        d = sign * (V - row)
        on = (np.abs(du) < HOLE_U) & (d > -HOLE_V[0]) & (d < HOLE_V[1])
        u, v, x = U[on], V[on], du[on]
        c = u - x
        a = _read(gray, m, c - 2 * HOLE_U - x, v)  # 左の境目で折り返す
        b = _read(gray, m, c + 2 * HOLE_U - x, v)
        w = (x + HOLE_U) / (2 * HOLE_U)
        w = np.where(np.abs(w - 0.5) < 0.12, (w - 0.38) / 0.24, w > 0.5)  # 中央の狭い範囲だけで混ぜる
        out[on] = np.clip(a * (1 - w) + b * w, 0, 255)
    return out


def with_mask(img, box, U, V, rng):
    """黒い枠。まっすぐな四角形で、コマとは少し傾き、余白も辺ごとに違う(コマの弓なりに沿わせると、答えを教えてしまう)"""
    t = (V - 14) / 12.5
    s = (U - box.center) / (box.width / 2)
    out, tilt = rng.uniform(*MASK_OUT, 4), rng.uniform(-0.3, 0.3, 4)
    dist = np.maximum.reduce([
        min(box.left.pos, box.left.mid) - out[0] + tilt[0] * t - U, U - max(box.right.pos, box.right.mid) - out[1] + tilt[1] * t,
        min(box.top.pos, box.top.mid) - out[2] + tilt[2] * s - V, V - max(box.bottom.pos, box.bottom.mid) - out[3] + tilt[3] * s])
    a = np.clip(0.5 - dist / 0.15, 0, 1)  # 縁は約0.15mmぼける
    return np.clip(img * a + 4 * (1 - a), 0, 255).astype(np.uint8)


def without_neighbors(img, m, box, U, V, rng):
    """隣のコマを、間の素抜けがそのまま続くように置き換える。明るさのむらは、上下の余白に合わせる"""
    out = img.astype(np.float32)
    smooth = cv2.GaussianBlur(img, (0, 0), 8)
    vs = np.arange(1.1, 27.05, 0.05)
    mid_v, half = (box.top.mid + box.bottom.mid) / 2, (box.bottom.mid - box.top.mid) / 2

    def rebate(u):  # 上下の余白の明るさ。コマのすぐ外
        return tuple(np.median([_read(smooth, m, u, np.full_like(u, v)) for v in vv], 0) for vv in ((0.3, 0.6, 0.9), (27.2, 27.5, 27.8)))

    for sign, e in ((-1, box.left), (1, box.right)):
        at = e.at(np.clip((vs - mid_v) / half, -1, 1))
        lines = np.stack([_read(img, m, at + sign * g, vs) for g in (0.35, 0.42, 0.49, 0.56)])
        grain = float(np.std(lines[0] - lines[2]) / 1.41)
        us = np.arange(0, 45, 0.25) * sign + e.pos
        lo, hi = (cv2.GaussianBlur(x[None], (0, 0), 6)[0] for x in rebate(us))
        w = (vs - 0.6) / 26.9
        profile = cv2.GaussianBlur(np.median(lines, 0)[None], (0, 0), 6)[0] - (lo[2] * (1 - w) + hi[2] * w)
        on = (sign * (U - e.at(np.clip((V - mid_v) / half, -1, 1))) > 0.6) & (V > 1.2) & (V < 26.95)
        on &= smooth < np.median(lines) * 1.08  # フィルムの外の光は残す
        u, v = sign * (U[on] - e.pos), V[on]
        w = (v - 0.6) / 26.9
        x = np.arange(0, 45, 0.25)
        base = np.interp(u, x, lo) * (1 - w) + np.interp(u, x, hi) * w + np.interp(v, vs, profile)
        out[on] = base + rng.normal(0, grain, on.sum())
    return np.clip(out, 0, 255).astype(np.uint8)


def with_cut(img, m, box, U, V, d, rng):
    """コマの上下の辺から d だけ外で、フィルムをまっすぐ切る。その先は、この写真の外の光の明るさで塗る"""
    u = np.linspace(box.center - box.width / 3, box.center + box.width / 3, 200)
    outside = np.median([np.median(_read(img, m, u, np.full_like(u, v))) for v in (-5.0, 33.0)])
    top, bottom = min(box.top.pos, box.top.mid) - d - V, V - max(box.bottom.pos, box.bottom.mid) - d  # 切り口から外への距離
    a = np.clip(0.5 + np.maximum(top, bottom) / 0.1, 0, 1)
    return np.clip(img * (1 - a) + (outside + rng.normal(0, 2, img.shape)) * a, 0, 255).astype(np.uint8)


def _one(job):
    from filmscan135.imaging.loader import encoded_gray, load_rgb
    row, out = job
    cv2.setNumThreads(1)
    if row["map"] is None or row["box"] is None:
        return
    gray = encoded_gray(load_rgb(row["path"]))
    U, V = _uv(row["map"], gray.shape)
    light = fill_holes(gray, row["map"], U, V)
    stem = row["path"].stem
    rng = np.random.default_rng(int(stem[4:8]))
    made = [light, with_mask(light, row["box"], U, V, rng), without_neighbors(light, row["map"], row["box"], U, V, rng)]
    made += [with_cut(light, row["map"], row["box"], U, V, d, rng) for d in CUTS.values()]
    for kind, img in zip(KINDS, made):
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tofile(out / f"{stem}_{kind}.jpg")


def load(folder: Path, stem: str, kind: str) -> np.ndarray:
    return cv2.imdecode(np.fromfile(folder / "images" / f"{stem}_{kind}.jpg", np.uint8), 0)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    images = folder / "images"
    images.mkdir(exist_ok=True)
    rows = pickle.loads((folder / "基準.pickle").read_bytes())
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 6))) as ex:
        list(ex.map(_one, [(r, images) for r in rows]))
    print(len(list(images.glob("*.jpg"))), "枚")
