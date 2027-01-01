"""サイズの混在と、2コマを1コマと取り違えないかの試験。ハーフ判(fs008、fs009)と通常判を、1本のフィルムとみなす。

ハーフ判の2コマ分(間を含む)は縦横比が約1.50で、通常判の1コマとほぼ同じ形になる(6x4.5の2コマと6x9の関係の代わり)。
使い方: python 混在.py 基準.pickleのフォルダ [混ぜる通常判のフォルダ名...]。先に 代用画像.py を流しておく
"""

from __future__ import annotations

import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from 評価 import WORKERS, errors, first_stage, focal, load, run, with_truth, wrong  # noqa: E402


def _reference(path):
    from filmscan135.imaging import constants as C
    from filmscan135.imaging.pipeline import analyze_photo
    return analyze_photo(path, C.HALF)


def _light(folder, path, m):
    from filmscan135.imaging.loader import encoded_gray, load_rgb
    from 代用画像 import _uv, fill_holes
    from filmscan135.imaging.quad_finder import shrink
    from filmscan135.imaging.quad_strip import first
    out = folder / "images" / f"{path.stem}_light.jpg"
    gray = encoded_gray(load_rgb(path))
    cv2.imencode(".jpg", fill_holes(gray, m, *_uv(m, gray.shape)), [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tofile(out)
    gray = load(folder, path.stem, "light")
    small, k = shrink(gray)
    return small, k, first(small, focal(gray.shape) * k)


def _rest(folder, stem, size, small, k, found, known, frames):
    """frames: この写真に写っているコマの、(写像、枠、確信度)"""
    from filmscan135.imaging.quad_roll import is_auto, second
    from filmscan135.imaging.quad_finder import finish
    c = second(small, found, focal(size) * k, known)
    if not c:
        return None, {}, 99.0, ["なし"], ""
    best = finish(load(folder, stem, "light"), c[0], k, focal(size))
    each = [errors(dict(f, human=f.get("human")), best) for f in frames]
    err, whole = min(each, key=lambda e: wrong((None, e[0])))
    return best, err, whole, is_auto(best, c[0], known, size[:2]), " ".join(f["confidence"][:4] for f in frames)


def main(folder: Path, mix: list[str]) -> None:
    from filmscan135.core.models import FrameSettings
    from filmscan135.imaging.loader import list_images
    from filmscan135.imaging.pipeline import decide
    from filmscan135.imaging.roll import compute_roll
    from filmscan135.imaging.quad_roll import groups
    base = Path(__file__).resolve().parents[1] / "Samples"
    full = [r for r in with_truth([r for r in pickle.loads((folder / "基準.pickle").read_bytes()) if r["box"] is not None]) if r["folder"] in mix]
    with ProcessPoolExecutor(min(WORKERS, 16), initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        photos = []
        for name in ("fs008", "fs009"):
            paths = list_images(base / name)
            seen = list(ex.map(_reference, paths))
            roll = compute_roll([a for s in seen for a in s])
            for p, s in zip(paths, seen):
                s = [a for a in s if a.map is not None]
                if s:
                    photos.append((name, p, s[0].size, [dict(map=a.map, box=d.box, confidence=d.confidence.value)
                                                        for a in s for d in [decide(a, roll, FrameSettings())] if d.box]))
        firsts = run(ex, _light, [(folder, p, f[0]["map"]) for _, p, _, f in photos])
        jobs = [(folder, p.stem, size, *f, frames) for (_, p, size, frames), f in zip(photos, firsts)]
        names = [n for n, *_ in photos]
        for r, got in zip(full, first_stage(ex, folder, full, "light")):
            jobs.append((folder, r["path"].stem, r["size"], *got, [r]))
            names.append(r["folder"])
        for title, use in (("ハーフ判だけ", range(len(photos))), ("混在", range(len(jobs)))):
            known = groups([jobs[i][5] for i in use])
            done = run(ex, _rest, [(*jobs[i][:6], known, jobs[i][6]) for i in use])
            print(f"== {title}  組 {[(round(a, 3), n) for a, n, *_ in known]}")
            for part in ("fs008", "fs009", *mix):
                s = [(jobs[i], d) for i, d in zip(use, done) if names[i] == part and (part in ("fs008", "fs009") or jobs[i][6][0]["sure"] != "なし")]
                if not s:
                    continue
                w, auto = np.array([wrong((None, d[1])) for _, d in s]), np.array([not d[3] for _, d in s])
                ends = np.array([d[2] for _, d in s])[auto]
                print(f"  {part} {len(s):3}枚 ≤0.3 {np.mean(w <= .3):.0%} ≤1 {np.mean(w <= 1):.0%} 中央値 {np.median(w):.3f} | 自動 {auto.sum()}({auto.mean():.0%}) うち誤り {(auto & (w > .3)).sum()} 端まで測って0.3超 {(ends > .3).sum()}/{np.isfinite(ends).sum()}")
                stop = [d[3] for (_, d), e in zip(s, w) if e <= 0.3 and d[3]]
                print(f"     正しく切れて止まったもの {len(stop)}枚の理由:", "、".join(f"{k} {n}(これだけ {stop.count([k])})" for k, n in Counter(x for y in stop for x in y).most_common()))
                for (j, d), e in zip(s, w):
                    if e > 0.3 and (not d[3] or part in ("fs008", "fs009")):
                        print("     " + ("★自動 " if not d[3] else ""), j[1][4:], d[4], " ".join(f"{k}{v:+.2f}" for k, v in sorted(d[1].items())),
                              f"| 差{d[0].margin:.2f} 比{d[0].aspect:.3f} {'・'.join(d[3])}" if d[0] else "なし")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] or ["fs006"])
