"""ブローニーと4x5の合成写真を作り、試作の検出を試す(中判大判検討.md の段階1)。

フィルム、コマの並び、反り、カメラを実寸(mm)で決めて写す。コマの中の像だけは、135の実写の濃淡を貼る。
作った写真の正解は、写した式から分かる。寸法と明るさは目安で、実物では確かめていない。

使い方: python 合成.py 基準.pickleのフォルダ [作る 評価] [巻の名前...]。同時に動かす数は環境変数 WORKERS。
環境変数 SEED で乱数の種を変えると、別の写真の組になる(調整に使っていない組で確かめるため)
"""

from __future__ import annotations

import os
import pickle
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

SEED = int(os.environ.get("SEED", 0))
SIZE = (2016, 1512)  # 写真。実際の半分の画素数
ACROSS = 56.0  # 画面の、フィルムの幅方向
FILM = 61.5  # フィルムの幅
LONG = {"645": 41.5, "66": 56.0, "67": 69.5, "68": 76.0, "69": 84.0, "612": 112.0}  # 画面の、長手方向
ALONG = np.linspace(-0.95, 0.95, 39)  # 正解の辺の点。辺の中央が0、角が±1。角の丸みにはかけない
SHEET, SHEET_FRAME = (127.0, 102.0), (120.0, 95.0)  # 4x5 の外形と像


@dataclass(frozen=True)
class Roll:
    sizes: tuple[str, ...]  # コマの順
    around: str = "light"  # light: 外は光。mask: 黒い枠。rail: 上下だけを黒い枠で押さえる
    gap: tuple[float, float] = (4.0, 7.0)  # コマの間
    density: float = 1.0  # 像の濃さの倍率
    curl: float = 1.0  # 反りの高さ [mm] の上限
    double: float = 0.0  # 縁の外へ、薄くにじむ像の幅 [mm]
    cut: bool = False  # コマごとに切り離す
    blank: tuple[int, ...] = ()  # 何も写っていない所にするコマ
    margin: tuple[float, float] = (1.25, 1.6)  # 写す範囲。コマの長い辺に対する比
    shift: float = 0.05  # 狙いのコマの、写真の中央からのずれの上限。写す幅に対する比
    focal: float = 1.0  # 実際の焦点距離 / 検出に渡す焦点距離
    across: float = ACROSS  # 画面の、フィルムの幅方向
    fog: tuple[float, float] = (0.0, 0.0)  # 両側の縁の、光線漏れのかぶりの深さ [mm]


MIX = ("67", "645", "66", "69", "645", "612", "66", "67", "68", "645", "69", "66")
ROLLS = {
    "645": Roll(("645",) * 12),
    "66": Roll(("66",) * 12),
    "67枠": Roll(("67",) * 10, "mask"),
    "69レール": Roll(("69",) * 8, "rail"),
    "混在": Roll(MIX, gap=(3.0, 14.0)),
    "混在レール": Roll(MIX[::-1], "rail", gap=(3.0, 14.0)),
    "薄い": Roll(("67", "67", "66", "67", "67", "66", "67", "67"), density=0.35),
    "反り二重": Roll(("66", "66", "645", "645", "66", "66", "645", "645"), curl=3.0, double=0.8),
    "切り離し": Roll(("67", "645", "67", "645", "67", "645", "67", "67"), cut=True),
    "続き": Roll(("66", "67", "66", "67", "66", "66", "67", "66"), blank=(1, 3, 5, 6)),
    "広く写す": Roll(("645", "645", "66", "66", "645", "645", "66", "66"), margin=(2.2, 2.6)),
    "重なり": Roll(("66",) * 8, gap=(-1.5, 2.0)),
    "4x5": Roll(("4x5",) * 10),
    "4x5枠": Roll(("4x5",) * 8, "mask"),
    # 検出の前提と、わざと合わせない巻
    "中央から外れる": Roll(("645", "66", "67", "645", "66", "67", "645", "66"), margin=(1.6, 1.9), shift=0.15),
    "焦点距離違い": Roll(("645", "66", "67", "645", "66", "67", "645", "66"), focal=1.15),
    "画面が狭い": Roll(("645", "66", "67", "645", "66", "67", "645", "66"), across=54.0),
    # 止める条件のしきい値を、実際に越える巻
    "幅が合わない": Roll(("645", "66", "67", "645", "66", "67", "645", "66"), across=51.0),  # 51 / 61.5 = 0.83。フィルムの両端が見えなければ、止まらない
    "中央を外す": Roll(("645", "66", "67", "645", "66", "67", "645", "66"), cut=True, margin=(2.5, 2.7), shift=0.21),  # 約4割のコマで、写真の中央がコマの外
    "寄り": Roll(("4x5",) * 10, margin=(1.13, 1.22), shift=0.01),  # 4x5の外形が、写真の端の近くに来る
    # 光線漏れ。フィルムの両側の縁が黒い(実物の fs012)
    "かぶり66": Roll(("66",) * 12, fog=(0.8, 2.2)),
    "かぶり混在": Roll(MIX, fog=(0.8, 2.2)),
    "かぶり薄い": Roll(("67", "645") * 5, fog=(0.8, 2.2), density=0.4),
}


# ---------------------------------------------------------------- 像。135の実写のコマの中の、素抜けからの濃さ


def picture(row) -> np.ndarray:
    from filmscan135.imaging.lattice import film_to_px
    from filmscan135.imaging.loader import encoded_gray, load_rgb
    from 代用画像 import _read
    cv2.setNumThreads(1)
    b, m = row["box"], row["map"]
    g = encoded_gray(load_rgb(row["path"]))
    u, v = np.meshgrid(np.linspace(b.left.mid + 0.8, b.right.mid - 0.8, 1410), np.linspace(b.top.mid + 0.6, b.bottom.mid - 0.6, 948))
    x = np.log(np.maximum(cv2.remap(g, *film_to_px(m, np.stack([u.ravel(), v.ravel()], 1)).astype(np.float32).T.reshape(2, *u.shape), 1), 3).astype(np.float32))
    s = np.linspace(b.left.mid + 2, b.right.mid - 2, 100)
    base = np.log(np.median(np.concatenate([_read(g, m, s, np.full_like(s, w)) for w in (b.top.mid - 0.7, b.bottom.mid + 0.7)])))
    return np.clip(base - x, -0.03, 4).astype(np.float16)


# ---------------------------------------------------------------- 写す


class Camera:
    """真上の近くから、反ったフィルムを写す。フィルムの座標は mm で、狙いのコマの中心が原点"""

    def __init__(self, rng, width: float, curl: float, across: float, turned: bool, focal: float, shift: float):
        a = np.radians(rng.uniform(-4, 4) + (90 if turned else 0))
        tx, ty = np.radians(rng.uniform(-4, 4, 2))
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(tx), -np.sin(tx)], [0, np.sin(tx), np.cos(tx)]])
        Ry = np.array([[np.cos(ty), 0, np.sin(ty)], [0, 1, 0], [-np.sin(ty), 0, np.cos(ty)]])
        self.R, self.f = Rx @ Ry @ Rz, focal
        self.d = focal * width / SIZE[0]
        self.shift = rng.uniform(-shift, shift, 2) * width
        self.curl, self.half, self.long = curl * rng.uniform(0.3, 1), across / 2, curl * rng.uniform(-0.5, 0.5)

    def px(self, uv: np.ndarray) -> np.ndarray:
        u, v = uv[..., 0], uv[..., 1]
        z = -self.curl * (1 - np.minimum((v / self.half) ** 2, 1.5)) - self.long * np.minimum((u / 60) ** 2, 2)  # 手前が負
        P = np.stack([u, v, z], -1) @ self.R.T
        P[..., :2] += self.shift
        k = self.f / (self.d + P[..., 2:])
        return P[..., :2] * k + (np.array(SIZE) - 1) / 2

    def film(self, px: np.ndarray) -> np.ndarray:
        uv = np.zeros(px.shape)
        for _ in range(12):  # ニュートン法。写像は平面に近い
            e, q = 1e-3, self.px(uv)
            a, b = (self.px(uv + (e, 0)) - q) / e, (self.px(uv + (0, e)) - q) / e
            r, det = px - q, a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            uv = uv + np.stack([r[..., 0] * b[..., 1] - r[..., 1] * b[..., 0], a[..., 0] * r[..., 1] - a[..., 1] * r[..., 0]], -1) / det[..., None]
        return uv


def _box(x, y, w, h, r):
    dx, dy = np.abs(x) - (w / 2 - r), np.abs(y) - (h / 2 - r)
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r


def layout(name: str) -> list[dict]:
    """巻の、コマの並び。1コマにつき、1枚の写真を撮る"""
    roll, rng = ROLLS[name], np.random.default_rng(zlib.crc32(name.encode()) + SEED)
    at, frames = 0.0, []
    for i, s in enumerate(roll.sizes):
        w = SHEET_FRAME[0] if s == "4x5" else LONG[s]
        gap = rng.uniform(*roll.gap)
        frames.append(dict(size=s, w=w, h=SHEET_FRAME[1] if s == "4x5" else roll.across, center=at + w / 2, pic=int(rng.integers(1 << 30)), blank=i in roll.blank, after=gap))
        at += w + gap
    return [dict(roll=name, i=i, frames=frames, seed=int(rng.integers(1 << 30))) for i, f in enumerate(frames) if not f["blank"]]


def shoot(shot: dict, pictures: list[np.ndarray], focal: float):
    """(写真, 写っているコマごとの 四隅と辺に沿った点 [px]。先頭が狙いのコマ)"""
    roll, rng = ROLLS[shot["roll"]], np.random.default_rng(shot["seed"])
    frames, me = shot["frames"], shot["frames"][shot["i"]]
    sheet = me["size"] == "4x5"
    fw, fh = me["w"], me["h"]
    turned = bool(rng.integers(2)) if fw / fh < 1.2 else False
    lengths = (fh, fw) if turned else (fw, fh)
    need = max(lengths[0], lengths[1] * SIZE[0] / SIZE[1])
    cam = Camera(rng, need * rng.uniform(*roll.margin), roll.curl, SHEET[1] if sheet else FILM, turned, focal * roll.focal, roll.shift)
    step = 8
    gx, gy = np.meshgrid(np.arange(0, SIZE[0] + step, step, float), np.arange(0, SIZE[1] + step, step, float))
    uv = cam.film(np.stack([gx, gy], -1)).astype(np.float32)
    X, Y = np.meshgrid(np.arange(SIZE[0], dtype=np.float32) / step, np.arange(SIZE[1], dtype=np.float32) / step)
    u, v = (cv2.remap(uv[..., k], X, Y, 1) for k in (0, 1))
    soft = rng.uniform(0.06, 0.18)  # 縁のぼけ [mm]

    def cover(d, s=soft):
        return np.clip(0.5 - d / s, 0, 1)

    off = rng.uniform(-0.4, 0.4)  # フィルムの幅の中での、画面のずれ
    dens, seen = np.zeros_like(u), []
    shown = [me] if sheet or roll.cut else frames
    for f in shown:
        c = f["center"] - me["center"]
        if f["blank"] or c - f["w"] / 2 > u.max() + 2 or c + f["w"] / 2 < u.min() - 2:
            continue
        pic = pictures[f["pic"] % len(pictures)]
        ph, pw = pic.shape
        if f["w"] < f["h"]:
            pic, (ph, pw) = pic.T, (pw, ph)
        k = min(pw / f["w"], ph / f["h"])  # 像を引き伸ばさずに、切り取って当てる
        x = cv2.remap(pic.astype(np.float32), (u - c) * k + pw / 2, v * k + ph / 2, 1, borderMode=cv2.BORDER_REPLICATE)
        d = _box(u - c, v, f["w"], f["h"], 0.4)
        a = cover(d)
        if roll.double:
            a = np.maximum(a, 0.25 * cover(d - roll.double * (0.5 + 0.5 * np.sin(np.arctan2(v, u - c)))))
        dens = np.maximum(dens, x * roll.density * a) if roll.gap[0] < 0 else dens + x * roll.density * a  # 重なったコマは濃い方
        L, R = c - f["w"] / 2, c + f["w"] / 2
        seen.append((f is me, dict(corners=cam.px(np.array([[L, -f["h"] / 2], [R, -f["h"] / 2], [R, f["h"] / 2], [L, f["h"] / 2]])),
                                   lines=[cam.px(np.array(p)) for p in ([[L, t * f["h"] / 2] for t in ALONG], [[R, t * f["h"] / 2] for t in ALONG],
                                                                        [[c + t * f["w"] / 2, -f["h"] / 2] for t in ALONG], [[c + t * f["w"] / 2, f["h"] / 2] for t in ALONG])],
                                   mm=min(f["w"], f["h"]))))
    # フィルムの範囲と、縁の印字(濃い文字と矢印)
    if sheet:
        film = _box(u - rng.uniform(-1, 1), v - rng.uniform(-1, 1), *SHEET, 1.0)
    else:
        i = shot["i"]
        lo = me["center"] - fw / 2 - (frames[i - 1]["after"] / 2 if i else 25)
        hi = me["center"] + fw / 2 + (me["after"] / 2 if i + 1 < len(frames) else 25)
        if not roll.cut:
            lo, hi = -25.0, frames[-1]["center"] + frames[-1]["w"] / 2 + 25
        film = np.maximum(np.abs(v - off) - FILM / 2, np.maximum(lo - me["center"] - u, u - (hi - me["center"])))
        ink = np.zeros((60, 1600), np.uint8)
        cv2.putText(ink, "  ".join(f"{rng.integers(1, 13)}  >  SAFETY {rng.integers(100, 999)} " for _ in range(9)), (0, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
        for side in (-1, 1):  # 端から0.3〜1.9mm
            y = (FILM / 2 - 0.3 - side * (v - off)) / 1.6 * 60
            dens += cv2.remap(ink, (u - u.min()) / 1.6 * 60 % 1600, y.astype(np.float32), 1, borderValue=0) / 255 * 0.5 * ((y > 0) & (y < 60))
    if roll.fog[1]:
        for side in (-1, 1):
            wave = np.interp(u, np.linspace(-200, 200, 80), rng.uniform(*roll.fog, 80)).astype(np.float32)  # 深さは長手方向に変わる
            dens += rng.uniform(1.2, 2.5) * np.exp(-(np.maximum(FILM / 2 - side * (v - off), 0) / wave) ** 2)
    r2 = ((X * step - SIZE[0] / 2) ** 2 + (Y * step - SIZE[1] / 2) ** 2) / (SIZE[0] / 2) ** 2
    slope = rng.uniform(-0.06, 0.06, 2)
    light = np.log(rng.uniform(225, 245)) - rng.uniform(0.02, 0.12) * r2 + slope[0] * (X * step / SIZE[0] - 0.5) + slope[1] * (Y * step / SIZE[1] - 0.5)
    base = rng.uniform(0.25, 0.65)
    inside = cover(film, 0.1)
    x = np.exp(light - (base + dens) * inside)
    black = np.full_like(u, -9.0)
    if roll.around != "light":
        ang = np.radians(rng.uniform(-0.4, 0.4))
        a, b = u * np.cos(ang) - v * np.sin(ang), u * np.sin(ang) + v * np.cos(ang)
        room = rng.uniform(1.2, 2.6, 4) * (1.4 if sheet else 1.0)
        black = np.maximum(-fh / 2 - room[2] - b, b - fh / 2 - room[3])
        if roll.around == "mask":
            black = np.maximum(black, np.maximum(-fw / 2 - room[0] - a, a - fw / 2 - room[1]))
    x = x * cover(black, 0.3) + 4 * (1 - cover(black, 0.3))
    x = cv2.GaussianBlur(x, (0, 0), 0.8) + rng.normal(0, 2.0, x.shape)
    seen.sort(key=lambda s: not s[0])
    return np.clip(x + 0.5, 0, 255).astype(np.uint8), [s for _, s in seen]


def _make(job):
    shot, folder = job
    cv2.setNumThreads(1)
    from 評価 import focal
    img, seen = shoot(shot, np.load(folder.parent / "像.npy", mmap_mode="r"), focal(SIZE))
    name = f"{shot['roll']}_{shot['i']:02d}"
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(folder / f"{name}.jpg")
    return dict(name=name, roll=shot["roll"], size=shot["frames"][shot["i"]]["size"], frames=seen)


# ---------------------------------------------------------------- 評価


def off_by(found, frame) -> tuple[float, float]:
    """四辺のうち最も悪い辺のずれ。(辺の中央の半分の平均, 端までの最大)。短辺を24とした値。

    平均だけでは、辺が傾いた誤りが打ち消し合って見えない
    """
    H = cv2.getPerspectiveTransform(frame["corners"].astype(np.float32), np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
    c = frame["corners"]
    w, h = np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3]), np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])
    scale = np.array([w, h]) / min(w, h) * 24
    to = lambda p: cv2.perspectiveTransform(np.asarray(p, float)[None], H)[0] * scale
    worst, mine = (0.0, 0.0), [to(p) for p in found.points.values()]
    half = np.abs(ALONG) <= 0.501
    for i, line in enumerate(frame["lines"]):
        ax, t = (0 if i < 2 else 1), to(line)
        near = []
        for m in mine:
            if np.ptp(m[:, 1 - ax]) > np.ptp(m[:, ax]):
                o = np.argsort(m[:, 1 - ax])
                e = np.interp(t[:, 1 - ax], m[o, 1 - ax], m[o, ax]) - t[:, ax]
                near.append((float(abs(e[half].mean())), float(np.abs(e).max())))
        worst = tuple(map(max, worst, min(near, default=(99.0, 99.0))))
    return worst


def film_of(row) -> str:
    """判型は、利用者が選ぶ"""
    return "sheet" if row["size"] == "4x5" else "strip"


def _see(job):
    folder, row = job
    cv2.setNumThreads(1)
    from filmscan135.imaging.quad_finder import shrink
    from filmscan135.imaging.quad_strip import first
    from 評価 import focal
    g = cv2.imdecode(np.fromfile(folder / f"{row['name']}.jpg", np.uint8), 0)
    small, k = shrink(g)
    return small, k, first(small, focal(SIZE) * k, film_of(row))


def _choose(job):
    folder, row, (small, k, found), known = job
    cv2.setNumThreads(1)
    from filmscan135.imaging import constants as C
    from filmscan135.imaging.quad_roll import is_auto, second
    from filmscan135.imaging.quad_finder import finish
    from 評価 import focal
    c = second(small, found, focal(SIZE) * k, known, film_of(row))
    if not c:
        return None, 99.0, 99.0, 99.0, ["なし"]
    g = cv2.imdecode(np.fromfile(folder / f"{row['name']}.jpg", np.uint8), 0)
    best = finish(g, c[0], k, focal(SIZE), C.STRONG)  # アプリと同じ呼び方
    e = [off_by(best, f) for f in row["frames"]]
    return best, *e[0], min((z[0] for z in e[1:]), default=99.0), is_auto(best, c[0], known, SIZE)


def main(folder: Path, what: list[str]) -> None:
    from filmscan135.imaging.quad_roll import groups
    out = folder / f"合成{SEED or ''}"
    out.mkdir(exist_ok=True)
    names = [n for n in ROLLS if n in what] or list(ROLLS)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 16))) as ex:
        if "作る" in what:
            if not (folder / "像.npy").exists():
                rows = [r for r in pickle.loads((folder / "基準.pickle").read_bytes()) if r["confidence"] == "high"]
                np.save(folder / "像.npy", np.stack(list(ex.map(picture, rows))))
            for n in names:
                (out / f"正解_{n}.pickle").write_bytes(pickle.dumps([]))
            made = list(ex.map(_make, [(s, out) for n in names for s in layout(n)]))
            for n in names:
                (out / f"正解_{n}.pickle").write_bytes(pickle.dumps([m for m in made if m["roll"] == n]))
        if "評価" not in what:
            return
        rows = [r for n in names for r in pickle.loads((out / f"正解_{n}.pickle").read_bytes())]
        seen = list(ex.map(_see, [(out, r) for r in rows]))
        known = {n: groups([s[2] for r, s in zip(rows, seen) if r["roll"] == n]) for n in names}
        done = list(ex.map(_choose, [(out, r, s, known[r["roll"]]) for r, s in zip(rows, seen)]))
    (out / "結果.pickle").write_bytes(pickle.dumps([dict(r, found=d[0], off=d[1], whole=d[2], other=d[3], why=d[4]) for r, d in zip(rows, done)]))
    total = Counter()
    for n in names:
        s = [(r, d) for r, d in zip(rows, done) if r["roll"] == n]
        good, auto, ends, other = (np.array(z) for z in ([d[1] <= 0.3 for _, d in s], [not d[4] for _, d in s], [d[2] > 0.3 for _, d in s], [d[3] <= 0.3 for _, d in s]))
        total.update({"枚": len(s), "正しい": int(good.sum()), "端までも0.3以内": int((good & ~ends).sum()), "自動": int(auto.sum()), "自動の誤り": int((auto & ~good).sum()), "自動で端が0.3超": int((auto & good & ends).sum())})
        print(f"{n} {len(s)}枚 ≤0.3 {good.mean():.0%} 隣のコマ {other.sum()} 自動 {auto.sum()} うち誤り {(auto & ~good).sum()}  組 {[(round(a, 3), c) for a, c, *_ in known[n]]}")
        for (r, d), g, a, e in zip(s, good, auto, ends):
            if not g or a and e:
                print(f"     {'★自動 ' if a else ''}{r['name']} {r['size']} ずれ{d[1]:.2f} 端まで{d[2]:.2f} 隣とのずれ{d[3]:.2f} 差{d[0].margin:.2f} 比{d[0].aspect:.3f} {'・'.join(d[4])}" if d[0] else f"     {r['name']} なし")
    print("合計", dict(total))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] or ["作る", "評価"])
