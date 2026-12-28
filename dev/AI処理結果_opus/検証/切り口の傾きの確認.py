"""傾いた切り口の掃引(合成した帯だけ。写真は読まない)。確認なしで0.3mmを超えて誤る条件を数える。

実行(リポジトリの直下で):
  .venv\\Scripts\\python.exe dev\\AI処理結果_opus\\検証\\切り口の傾きの確認.py --save 結果.json
  .venv\\Scripts\\python.exe dev\\AI処理結果_opus\\検証\\切り口の傾きの確認.py --compare 前の結果.json
"""

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))

from film import Film, analysis  # noqa: E402

from filmscan135.core.models import Confidence, FrameSettings, RollValues  # noqa: E402
from filmscan135.imaging.pipeline import decide  # noqa: E402

ROLL = dict(phi=1.0, width=36.9, top=1.60, bottom=26.45, n_frames=8)
SIDES = (-1, 1)
DISTANCES = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)  # 縁から切り口まで。負はコマの内側
LONGER = (0.0, 0.5)  # このコマの長さ − ロール値
SLANTS = (-0.35, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35)
LITS = (0.05, 0.1, 0.15, 0.2, 2.0)  # 写っている透過光の幅
DENSITIES = (0.03, 0.12, 0.6)


def run(case):
    side, distance, longer, slant, lit, density = case
    f = Film(light=0.5, slant=slant, width=36.9 + longer, density=density)
    end = f.center + side * (f.width / 2 + distance)
    u = (end - lit, 29.0) if side < 0 else (-29.0, end + lit)
    f = replace(f, u=u, ends=(end, np.inf) if side < 0 else (-np.inf, end))
    d = decide(analysis(f), RollValues(**ROLL), FrameSettings())
    goal = [f.center - f.width / 2, f.center + f.width / 2]
    goal[side > 0] += side * min(distance, 0)
    error = max(abs(d.box.left.mid - goal[0]), abs(d.box.right.mid - goal[1]))
    return d.confidence is Confidence.REVIEW, float(error)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    cases = list(itertools.product(SIDES, DISTANCES, LONGER, SLANTS, LITS, DENSITIES))
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, cases, chunksize=20))

    def wrong(r):
        return not r[0] and r[1] > 0.3

    print(f"{len(cases)}通り: 要確認 {sum(r[0] for r in results)}、確認なしの0.3mm超 {sum(map(wrong, results))}")
    for name, i, values in (("コマ長の差", 2, LONGER), ("傾き", 3, SLANTS), ("透過光の幅", 4, LITS)):
        counts = [f"{v}: {sum(wrong(r) for c, r in zip(cases, results) if c[i] == v)}" for v in values]
        print(f"  {name}ごとの誤り  " + "  ".join(counts))
    if args.compare:
        before = json.loads(args.compare.read_text("utf8"))
        new = [c for c, a, b in zip(cases, before, results) if wrong(b) and not wrong(a)]
        fixed = sum(wrong(a) and not wrong(b) for a, b in zip(before, results))
        print(f"前の結果と比べて: 直った誤り {fixed}、新しい誤り {len(new)}")
        for c in new[:12]:
            print("    新しい誤り(側, 切り口, コマ長の差, 傾き, 透過光, 濃さ):", c)
        more = sum(b[0] and not a[0] for a, b in zip(before, results))
        less = sum(a[0] and not b[0] for a, b in zip(before, results))
        print(f"  要確認に変わった {more}、要確認でなくなった {less}")
    if args.save:
        args.save.write_text(json.dumps(results), "utf8")


if __name__ == "__main__":
    main()
