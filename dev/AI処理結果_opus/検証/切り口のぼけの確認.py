"""ライトボックスのぼけた端と、コマの間の反射の掃引(設計書4.3、11.3の「1.30の確認」)。

実行(リポジトリの直下で):
  .venv\\Scripts\\python.exe dev\\AI処理結果_opus\\検証\\切り口のぼけの確認.py           # 合成した帯だけ。約30秒
  .venv\\Scripts\\python.exe dev\\AI処理結果_opus\\検証\\切り口のぼけの確認.py --photos  # 実写199枚の端をコマの間で切り詰める。約1分半
"""

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))

from film import PPM, Film, analysis, ln_strip  # noqa: E402

from filmscan135.core.models import Confidence, FrameSettings, RollValues  # noqa: E402
from filmscan135.imaging import pipeline as P  # noqa: E402
from filmscan135.imaging.film_end import cover_film_ends  # noqa: E402
from filmscan135.imaging.roll import compute_roll  # noqa: E402

ROLL = RollValues(1.0, 36.9, 1.60, 26.45, 8)
DISTANCES = (0.2, 0.3, 0.4, 0.5, 0.7)  # 縁から切り口まで
LITS = (0.1, 0.2, 0.25, 0.4, 0.8)  # 切り口からライトボックスの端まで
BLURS = (0, 1, 2, 3)  # ぼけの標準偏差 [列]。1列は0.025mm
DARKS = (20, 70)  # ライトボックスの外の明るさ
SLANTS = (0.0, 0.2)
BORDERS = (0.15, 0.3, 0.5, 0.7, 0.9)  # 実写で、縁から写真の端まで
SAMPLES = Path(__file__).resolve().parents[2] / "Samples"


def synthetic(case):
    side, distance, lit, blur, dark, slant = case
    f = Film(light=0.5, lit=lit, slant=slant)
    end = f.center + side * (f.width / 2 + distance)
    f = replace(f, ends=(end, np.inf) if side < 0 else (-np.inf, end))
    strip = ln_strip(f)
    strip[strip < np.log(40.0)] += np.float32(np.log(dark / 20.0))
    if blur:
        strip = np.log(cv2.GaussianBlur(np.exp(strip), (0, 0), blur, borderType=cv2.BORDER_REPLICATE)).astype(np.float32)
    d = P.decide(analysis(f, strip=strip), ROLL, FrameSettings())
    error = max(abs(d.box.left.mid - (f.center - f.width / 2)), abs(d.box.right.mid - (f.center + f.width / 2)))
    return d.confidence is Confidence.REVIEW, float(error)


def analyzed(path):
    """解析の結果と、切り口を塗りつぶす前の帯"""
    strips = []

    def keep(strip, u0, visible):
        strips.append(strip)
        return cover_film_ends(strip, u0, visible)

    P.cover_film_ends = keep
    try:
        return P.analyze(path), strips[0] if strips else None
    finally:
        P.cover_film_ends = cover_film_ends


def cropped(roll, item):
    """HIGH のコマの、切り口の写っていない側を縁の少し外で切り詰めて、切り口を見つけた条件"""
    a, strip = item
    d = P.decide(a, roll, FrameSettings())
    if d.confidence is not Confidence.HIGH:
        return []
    found = []
    for side, distance in itertools.product((-1, 1), BORDERS):
        i = int(side > 0)
        edge = (d.box.left.mid, d.box.right.mid)[i] + side * distance
        if np.isfinite(a.film[i]) or not a.visible[0] < edge < a.visible[1]:
            continue
        n = strip.shape[1]
        x = round((edge - a.u0) * PPM)
        cut = slice(x, n) if side < 0 else slice(0, x)
        u0 = a.u0 + cut.start / PPM
        visible = (edge, a.visible[1]) if side < 0 else (a.visible[0], edge)
        film = cover_film_ends(np.ascontiguousarray(strip[:, cut]), u0, visible)[1]
        found.append((a.frame_id, side, distance, bool(np.isfinite(film[i]))))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.photos:
            rows = []
            for folder in (SAMPLES, *sorted(SAMPLES.glob("fs00*"))):
                items = list(pool.map(analyzed, sorted(folder.glob("*.HEIC"))))
                roll = compute_roll([a for a, _ in items])
                for r in pool.map(partial(cropped, roll), items):
                    rows += r
            wrong = [r[:3] for r in rows if r[3]]
            print(f"{len(rows)}通り: 切り口の誤検出 {len(wrong)}", *wrong)
            return
        cases = list(itertools.product((-1, 1), DISTANCES, LITS, BLURS, DARKS, SLANTS))
        results = list(pool.map(synthetic, cases, chunksize=10))
    wrong = [c for c, (review, error) in zip(cases, results) if not review and error > 0.3]
    print(f"{len(cases)}通り: 要確認 {sum(r[0] for r in results)}、確認なしの0.3mm超 {len(wrong)}")
    for name, i, values in (("光の幅", 2, LITS), ("ぼけ", 3, BLURS)):
        print(f"  {name}ごとの誤り  " + "  ".join(f"{v}: {sum(c[i] == v for c in wrong)}" for v in values))


if __name__ == "__main__":
    main()
