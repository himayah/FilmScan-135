"""検出した四辺を元の写真に重ねた画像と、正解との差の表を作る(設計書11.3)。

    python tools/overlay.py 写真のフォルダ ... [--truth 正解.json | --no-truth] [--out 出力先]

1つのフォルダを1本のロールとして、自動の判定だけを行う(手動の指定は使わない)。
ハーフ判のフォルダには --half を付ける。
正解の記録がなければ、処理を始めずに止まる。正解と比べずに描くだけなら --no-truth を付ける。
結果は、それぞれのフォルダの「検出結果」に置く。元の写真は変えない。
  画像: 赤=測定した辺、黄=推定した辺・ロール値、水色の十字=正解、緑の丸=送り穴の位置
  検出結果.csv: コマごとの確信度、理由、四辺の得点と正解との差 [mm](検出 − 正解)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from common import EDGES, TRUTH_NAME, TruthError, draw_text, load_truth
from PIL import Image

from filmscan135.core.models import Confidence, EdgeSource, FrameAnalysis, FrameBox, FrameDecision, FrameFormat, FrameSettings, RollValues
from filmscan135.imaging import constants as C
from filmscan135.imaging.lattice import film_to_px, px_to_film
from filmscan135.imaging.loader import list_images, load_rgb
from filmscan135.imaging.pipeline import analyze_photo, decide, doubt_overlaps
from filmscan135.imaging.roll import compute_roll, mixed_film

LONG_SIDE = 1600
LARGE = 0.3  # これを超える差は誤りとみなす(11.3の合格基準)
SIDES = {"L": "left", "R": "right", "T": "top", "B": "bottom"}
LABELS = {Confidence.HIGH: "HIGH", Confidence.ESTIMATED: "ESTIMATED(一部推定)", Confidence.REVIEW: "REVIEW(要確認)",
          Confidence.FAILED: "FAILED"}
RED, YELLOW, GREEN, CYAN = (0, 0, 255), (0, 210, 255), (0, 255, 0), (255, 255, 0)  # BGR


def edge_t(box: FrameBox, key: str, u: float, v: float) -> float:
    """点 (u, v) の、辺に沿った位置。辺の両端が ±1"""
    a, b, x = (box.top, box.bottom, v) if key in "LR" else (box.left, box.right, u)
    return float(np.clip(2 * (x - a.pos) / (b.pos - a.pos) - 1, -1, 1))


def errors(a: FrameAnalysis, box: FrameBox, truth: dict) -> dict[str, float]:
    """検出した辺 − 正解 [mm]。辺は傾きや弓なりがあるので、正解を記録した点の所で比べる"""
    if list(a.size) != list(truth["size"]):
        raise TruthError(f"{a.frame_id}: 正解を記録したときと写真の大きさが違います")
    out = {}
    for k in EDGES:
        if truth.get(k) is not None:
            u, v = px_to_film(a.map, truth[k])[0]
            found = getattr(box, SIDES[k]).at(edge_t(box, k, u, v))
            out[k] = float(found - (u if k in "LR" else v))
    return out


def edge_points(box: FrameBox, key: str) -> np.ndarray:
    """辺に沿った点 (u, v)"""
    t = np.linspace(-1, 1, 41)
    a, b = (box.top, box.bottom) if key in "LR" else (box.left, box.right)
    along = (a.pos + b.pos) / 2 + t * (b.pos - a.pos) / 2
    across = getattr(box, SIDES[key]).at(t)
    return np.stack([across, along] if key in "LR" else [along, across], 1)


def draw(rgb: np.ndarray, a: FrameAnalysis, box: FrameBox, truth: dict, text: str) -> np.ndarray:
    k = LONG_SIDE / max(rgb.shape[:2])
    img = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[..., ::-1].copy()

    def at(px):
        return np.round((np.asarray(px) + 0.5) * k - 0.5).astype(np.int32)

    for key in EDGES:
        color = RED if getattr(box, SIDES[key]).source is EdgeSource.MEASURED else YELLOW
        cv2.polylines(img, [at(film_to_px(a.map, edge_points(box, key)))], False, color, 2, cv2.LINE_AA)
        if truth.get(key) is not None:
            cv2.drawMarker(img, tuple(int(x) for x in at(truth[key])), CYAN, cv2.MARKER_CROSS, 22, 2)
    holes = [(i * C.PITCH, v) for i in range(-C.HOLE_INDEX_MAX, C.HOLE_INDEX_MAX + 1) for v in (0, C.ROW_GAP)]
    for x, y in at(film_to_px(a.map, holes)):
        cv2.circle(img, (int(x), int(y)), 4, GREEN, 1, cv2.LINE_AA)
    return draw_text(img, (12, 10), text, 26)


def _decide(roll: RollValues, a: FrameAnalysis) -> FrameDecision:
    return decide(a, roll, FrameSettings())


def _finish(job) -> tuple[dict, dict[str, float], Confidence]:
    a, d, truth, out = job
    row = {"コマ": a.frame_id, "確信度": d.confidence.name, "逆向き": d.turned, "理由": " / ".join(d.reasons)}
    if d.box is None:
        return row, {}, d.confidence
    err = errors(a, d.box, truth) if truth else {}
    for k in EDGES:
        e = getattr(d.box, SIDES[k])
        row |= {f"{k}_由来": e.source.value, f"{k}_得点": f"{e.score:.2f}",
                f"{k}_差mm": f"{err[k]:+.3f}" if k in err else ""}
    lines = [f"{a.frame_id}  {LABELS[d.confidence]}{'  逆向き' if d.turned else ''}", " / ".join(d.reasons)]
    if err:
        lines.append("正解との差 " + "  ".join(f"{k}{x:+.2f}" for k, x in err.items()) + " mm")
    img = draw(load_rgb(a.path), a, d.box, truth, "\n".join(x for x in lines if x))
    Image.fromarray(img[..., ::-1]).save(out / f"{a.frame_id.replace('|', '_')}.jpg", quality=88)
    return row, err, d.confidence


def process(folder: Path, truth: dict[str, dict] | None, out: Path, ex,
            fmt: FrameFormat = C.FULL) -> list[tuple[dict, dict[str, float], Confidence]]:
    items = [a for found in ex.map(partial(analyze_photo, fmt=fmt), list_images(folder)) for a in found]
    roll: RollValues = compute_roll(items)
    out.mkdir(parents=True, exist_ok=True)
    found = doubt_overlaps(items, dict(zip([a.frame_id for a in items], ex.map(partial(_decide, roll), items))))
    done = list(ex.map(_finish, [(a, found[a.frame_id], (truth or {}).get(a.frame_id, {}), out) for a in items]))
    with open(out / "検出結果.csv", "w", encoding="utf-8-sig", newline="") as f:
        names = list(dict.fromkeys(k for row, *_ in done for k in row))
        w = csv.DictWriter(f, names, restval="")
        w.writeheader()
        w.writerows(row for row, *_ in done)
    phi = "なし" if roll.phi is None else f"{roll.phi:.2f}"
    print(f"\n■ {folder}  {len(done)}コマ")
    print(f"ロール値: 位相 {phi}  コマ長 {roll.width:.2f}  上 {roll.top:.2f}  下 {roll.bottom:.2f}  基準 {roll.n_frames}コマ")
    if mixed_film(roll):
        print("警告: 別のフィルムが混ざっている可能性があります:", ", ".join(roll.mixed) or "位相がばらばらで、コマは特定できません")
    print("逆向きと判定:", ", ".join(row["コマ"] for row, *_ in done if row["逆向き"]) or "なし")
    summarize(done, truth is not None)
    return done


def summarize(done, compared: bool) -> None:
    """確信度ごとの枚数と、正解との差。正解と比べられないコマを、誤りなしと見間違えないように必ず知らせる"""
    count = Counter(c for *_, c in done)
    print("  ".join(f"{c.name} {count[c]}({count[c] / len(done):.0%})" for c in Confidence))
    if not compared:
        print("正解とは比べていません(--no-truth)")
        return
    for group, chosen in (("HIGHとESTIMATED", (Confidence.HIGH, Confidence.ESTIMATED)), ("REVIEW", (Confidence.REVIEW,))):
        frames = [(row["コマ"], err) for row, err, c in done if c in chosen]
        unknown = [name for name, err in frames if not err]
        if unknown:
            print(f"警告: {group}: 正解と比べられないコマ {len(unknown)}/{len(frames)}"
                  f"(記録がないか、四辺とも読めない): {', '.join(unknown)}")
        e = [(abs(x), name, k) for name, err in frames for k, x in err.items()]
        if not e:
            continue
        v = [x for x, *_ in e]
        print(f"{group}: 正解のある辺 {len(v)}/{4 * len(frames)}  差の中央値 {np.median(v):.3f}  95%点 {np.percentile(v, 95):.3f}"
              f"  最大 {max(v):.3f} mm  {LARGE}mm超 {sum(x > LARGE for x in v)}")
        for x, name, k in sorted(e, reverse=True):
            if x > LARGE:
                print(f"  {name} {k} {x:.2f}mm")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="検出した四辺を元の写真に重ねた画像と、正解との差の表を作る")
    ap.add_argument("folders", type=Path, nargs="+", help="写真のフォルダ。1つが1本のロール")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--no-truth", action="store_true", help="正解と比べず、検出した枠を描くだけにする")
    which.add_argument("--truth", type=Path, help=f"annotate.py の記録(既定は、各フォルダの {TRUTH_NAME})")
    ap.add_argument("--out", type=Path, help="出力先(既定は、各フォルダの「検出結果」)。中にフォルダの名前で分けて置く")
    ap.add_argument("--half", action="store_true", help="ハーフ判のフォルダ")
    a = ap.parse_args(argv)
    for f in a.folders:
        if not f.is_dir():
            ap.error(f"フォルダがありません: {f}")
        if not list_images(f):
            ap.error(f"写真がありません: {f}")
        if not a.no_truth and not (p := a.truth or f / TRUTH_NAME).is_file():
            ap.error(f"正解の記録がありません: {p}(annotate.py で作る。枠を描くだけなら --no-truth を付ける)")
    if a.out and len({f.resolve().name for f in a.folders}) < len(a.folders):
        ap.error("--out を使うときは、同じ名前のフォルダを並べられません")
    try:
        with ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 2) - 1)),
                                 initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            done = []
            for f in a.folders:
                truth = None if a.no_truth else load_truth(a.truth or f / TRUTH_NAME)
                out = a.out / f.resolve().name if a.out else f / "検出結果"
                done += process(f, truth, out, ex, C.HALF if a.half else C.FULL)
                print("出力先:", out)
        if len(a.folders) > 1:
            print(f"\n■ 合計  {len(done)}コマ")
            summarize(done, not a.no_truth)
    except TruthError as ex:
        print(ex)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
