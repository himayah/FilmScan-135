"""穴を使わない検出を、穴による結果と比べる。

使い方: python 評価.py 基準.pickleのフォルダ 種類(light、mask、blank、edge115、edge160) [フォルダ名...]
第1段の結果は、検出のコードと画像が変わらなければ使い回す。同時に動かす数は環境変数 WORKERS
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from 代用画像 import CUTS, load  # noqa: E402


WORKERS = int(os.environ.get("WORKERS", 18))


def focal(size) -> float:
    return 25 / 43.27 * float(np.hypot(*size))  # iPhone 17 Pro の広角。35mm換算 25mm


def human() -> dict:
    """人が付けた正解。コマ → 写真の画素での辺ごとの1点"""
    base, out = Path(__file__).resolve().parents[1] / "Samples", {}
    for p in [base / "正解_M2.5.json", *sorted(base.glob("fs*/正解.json"))]:
        out.update({Path(k).stem: v for k, v in json.loads(p.read_text("utf8"))["frames"].items()})
    return out


def errors(row, found) -> tuple[dict[str, float], float]:
    """(正解の辺ごとの差 [mm]。外側が正。, 穴による枠との、辺の端までの最大の差)。

    辺ごとの差は、人の正解があればその1点で、なければ穴による枠の、辺の中央の平均で測る。平均では、辺が傾いた誤りが
    打ち消し合うので、端までの差も出す。穴による判定がHIGHでなければ nan
    """
    from filmscan135.imaging.lattice import px_to_film
    if found is None or found.quad is None:
        return {}, 99.0
    box, m = row["box"], row["map"]
    if row["human"]:
        mid = {k: px_to_film(m, [p])[0] for k, p in row["human"].items()}
    out, whole = {}, 0.0
    lines = {k: px_to_film(m, p) for k, p in found.points.items()}
    for k, p in lines.items():  # 見つけた辺が、フィルム座標のどの向きか
        d = p[10] - np.mean([q[10] for q in lines.values()], 0)
        name = ("R" if d[0] > 0 else "L") if abs(np.ptp(p[:, 0])) < abs(np.ptp(p[:, 1])) else ("B" if d[1] > 0 else "T")
        ax, sign = (0 if name in "LR" else 1), (1 if name in "RB" else -1)
        order = np.argsort(p[:, 1 - ax])
        at = lambda z: np.interp(z, p[order, 1 - ax], p[order, ax])
        e = dict(L=box.left, R=box.right, T=box.top, B=box.bottom)[name]
        c, h = ((box.top.mid + box.bottom.mid) / 2, (box.bottom.mid - box.top.mid) / 2) if ax == 0 else (box.center, box.width / 2)
        if row["human"]:
            t = mid[name]
            out[name] = float(sign * (at(t[1 - ax]) - t[ax]))
        else:
            z = c + h * np.linspace(-0.5, 0.5, 11)
            out[name] = float(sign * np.mean(at(z) - e.at((z - c) / h)))
        z = c + h * np.linspace(-0.92, 0.92, 41)
        whole = max(whole, float(np.abs(at(z) - e.at((z - c) / h)).max()))
    return out, whole if row["confidence"] == "high" else np.nan


def with_truth(rows) -> list[dict]:
    """人の正解が4辺そろっていれば使う。付いていないコマは、穴による判定がHIGHのものだけを正解とみなす。

    写真での左右上下を、フィルム座標の向きに直す
    """
    from filmscan135.imaging.lattice import px_to_film
    known, out = human(), []
    for r in rows:
        t = known.get(r["path"].stem)
        r = dict(r, human=None)
        if t and all(t.get(k) for k in "LRTB") and t["size"] == list(r["size"]) and r["path"].stem not in WRONG_TRUTH:
            uv = np.array([px_to_film(r["map"], [t[k]])[0] for k in "LRTB"])
            c = uv.mean(0)
            names = {}
            for p, k in zip(uv - c, "LRTB"):
                name = ("R" if p[0] > 0 else "L") if abs(p[0]) / 18.5 > abs(p[1]) / 12.4 else ("B" if p[1] > 0 else "T")
                names[name] = t[k]
            r["human"] = names if len(names) == 4 else None
        r["sure"] = "人" if r["human"] else "穴" if r["confidence"] == "high" else "なし"
        out.append(r)
    return out


WRONG_TRUTH = {"IMG_0606", "IMG_0616"}  # 利用者が、印の誤りと確かめたコマ


def _guard(fn, job):
    cv2.setNumThreads(1)
    try:
        return fn(*job)
    except Exception:
        return traceback.format_exc()


def _first(folder, row, kind):
    from filmscan135.imaging.quad_finder import shrink
    from filmscan135.imaging.quad_strip import first
    small, k = shrink(load(folder, row["path"].stem, kind))
    return small, k, first(small, focal(row["size"]) * k)


def _second(row, small, k, found, known):
    from filmscan135.imaging.quad_roll import second
    return second(small, found, focal(row["size"]) * k, known)


def _finish(folder, row, kind, k, best):
    from filmscan135.imaging.quad_finder import finish
    best = finish(load(folder, row["path"].stem, kind), best, k, focal(row["size"]))
    return best, *errors(row, best)


def run(ex, fn, jobs):
    done = list(ex.map(_guard, [fn] * len(jobs), jobs))
    broken = [d for d in done if isinstance(d, str)]
    if broken:
        raise SystemExit(f"例外 {len(broken)}件。最初の1件:\n{broken[0]}")
    return done


def first_stage(ex, folder, rows, kind) -> list:
    """第1段の結果。検出のコードか、そのコマの画像が変わっていれば計算し直す"""
    cache = folder / f"第1段_{kind}.pickle"
    old = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    code = code_hash()
    old = {k: v for k, v in old.items() if isinstance(v, dict) and v["code"] == code}
    stamps = {}
    for r in rows:
        s = (folder / "images" / f"{r['path'].stem}_{kind}.jpg").stat()
        stamps[r["path"].stem] = (s.st_size, s.st_mtime_ns)
    todo = [r for r in rows if old.get(r["path"].stem, {}).get("image") != stamps[r["path"].stem]]
    for r, got in zip(todo, run(ex, _first, [(folder, r, kind) for r in todo])):
        old[r["path"].stem] = dict(code=code, image=stamps[r["path"].stem], got=got)
    if todo:
        cache.write_bytes(pickle.dumps(old))
    return [old[r["path"].stem]["got"] for r in rows]


def report(rows, done, title, why=None):
    some = [(r, d, w) for r, d, w in zip(rows, done, why or [None] * len(rows)) if r["sure"] != "なし"]
    for part, names in (("fs001-4", ("fs001", "fs002", "fs003", "fs004")), ("fs005-7", ("fs005", "fs006", "fs007"))):
        s = [x for x in some if x[0]["folder"] in names]
        if not s:
            continue
        worst = np.array([wrong(d) for _, d, _ in s])
        line = (f"{title} {part} {len(s):3}コマ ≤0.15 {np.mean(worst <= .15):.0%} ≤0.3 {np.mean(worst <= .3):.0%} ≤1 {np.mean(worst <= 1):.0%}"
                f" 中央値 {np.median(worst):.3f}")
        if why:
            auto = np.array([not w for _, _, w in s])
            line += f" | 自動 {auto.sum()}({auto.mean():.0%}) うち誤り {(auto & (worst > .3)).sum()}"
            ends = np.array([d[2] for _, d, _ in s])[auto]
            line += f" 端まで測ると最大 {np.nanmax(ends, initial=0):.2f}、0.3超 {(ends > .3).sum()}/{np.isfinite(ends).sum()}"
        print(line)
        if why:
            for (r, d, w), e in zip(s, worst):
                if e > 0.3 or not w and d[2] > 0.3:
                    f = d[0]
                    print("     " + ("★自動 " if not w else ""), r["folder"], r["path"].stem[4:], r["confidence"][:4], " ".join(f"{k}{v:+.2f}" for k, v in sorted(d[1].items())),
                          f"端まで{d[2]:.2f} | 差{f.margin:.2f} 比{f.aspect:.3f} 直角{f.skew:+.1f} {'・'.join(w)}" if f else "なし")


def snapped(rows, done, cut: float) -> str:
    """外れたコマのうち、上か下の辺がフィルムの切り口の位置にあるもの"""
    bad = [d[1] for r, d in zip(rows, done) if r["sure"] != "なし" and wrong(d) > 0.3]
    return f"外れ {len(bad)}コマのうち、上か下が切り口の位置 {sum(any(abs(e.get(k, 99) - cut) < 0.45 for k in 'TB') for e in bad)}"


def wrong(d) -> float:
    return max(abs(v) for v in d[1].values()) if len(d[1]) == 4 else 99.0


def main(folder: Path, kind: str, only: list[str]) -> None:
    from filmscan135.imaging.quad_roll import groups
    rows = with_truth([r for r in pickle.loads((folder / "基準.pickle").read_bytes()) if r["box"] is not None])
    if only:
        rows = [r for r in rows if r["folder"] in only]
    with ProcessPoolExecutor(min(WORKERS, len(rows))) as ex:
        t = time.perf_counter()
        firsts = first_stage(ex, folder, rows, kind)
        t1 = time.perf_counter() - t
        known = {n: groups([f[2] for r, f in zip(rows, firsts) if r["folder"] == n]) for n in sorted({r["folder"] for r in rows})}
        seconds = run(ex, _second, [(r, *f, known[r["folder"]]) for r, f in zip(rows, firsts)])
        t2 = time.perf_counter() - t - t1
        picks = [(f[2], s) for f, s in zip(firsts, seconds)]
        jobs = [(folder, r, kind, f[1], c[0]) for r, f, p in zip(rows, firsts, picks) for c in p if c]
        ends = iter(run(ex, _finish, jobs))
        done = [[next(ends) if c else (None, {}, 99.0) for c in p] for p in picks]
        print(f"== {kind}  秒 {t1:.0f}+{t2:.0f}+{time.perf_counter() - t - t1 - t2:.0f}  組", {n: [(round(a, 3), c) for a, c, *_ in g] for n, g in known.items()})
    report(rows, [d[0] for d in done], "1枚だけ")
    from filmscan135.imaging.quad_roll import is_auto
    why = [is_auto(d[1][0], p[1][0], known[r["folder"]], r["size"]) if p[1] else ["なし"] for r, d, p in zip(rows, done, picks)]
    report(rows, [d[1] for d in done], "フォルダ", why)
    if kind in CUTS:
        print(snapped(rows, [d[1] for d in done], CUTS[kind]))
    (folder / f"結果_{kind}.pickle").write_bytes(pickle.dumps(
        [dict(why=w, id=r["path"].stem, folder=r["folder"], confidence=r["confidence"], one=d[0], all=d[1], pool=p[1]) for r, d, p, w in zip(rows, done, picks, why)]))


def code_hash() -> str:
    from filmscan135.imaging import constants, frame_finder, quad_finder
    files = (Path(m.__file__) for m in (quad_finder, constants, frame_finder))
    return hashlib.sha1(b"".join(f.read_bytes() for f in files)).hexdigest()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
