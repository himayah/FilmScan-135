"""段階0の準備: 135の実写を今の処理(送り穴を使う)にかけ、正解とする写像と枠を保存する。

使い方: python 基準.py 出力先のフォルダ
"""

from __future__ import annotations

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[2]
FOLDERS = [f"fs{n:03d}" for n in range(1, 8)]  # 通常サイズ。fs008とfs009はハーフ判


def main(out: Path) -> None:
    from filmscan135.core.models import FrameSettings
    from filmscan135.imaging.loader import list_images
    from filmscan135.imaging.pipeline import analyze, decide
    from filmscan135.imaging.roll import compute_roll

    rows = []
    with ProcessPoolExecutor(8, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        for name in FOLDERS:
            items = list(ex.map(analyze, list_images(REPO / "dev" / "Samples" / name)))
            roll = compute_roll(items)
            for a in items:
                d = decide(a, roll, FrameSettings())
                rows.append(dict(folder=name, id=a.frame_id, path=a.path, size=a.size, map=a.map, box=d.box,
                                 confidence=d.confidence.value, reasons=d.reasons, film=a.film, visible=a.visible,
                                 u=(a.u0, a.u1), lattice=a.lattice))
            print(name, len(items), sum(r["confidence"] == "high" for r in rows if r["folder"] == name), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "基準.pickle").write_bytes(pickle.dumps(rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
