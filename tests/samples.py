"""実写のサンプル(環境変数 FILMSCAN135_SAMPLES)を使うテストの共通部分。"""

from __future__ import annotations

import csv
import json
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from filmscan135.core.models import FrameAnalysis, FrameBox, FrameSettings, RollValues
from filmscan135.imaging.pipeline import analyze, decide
from filmscan135.imaging.roll import compute_roll

REFERENCE = Path(__file__).resolve().parents[1] / "dev" / "AI処理結果_opus"
TURNED = {f"IMG_{i:04d}" for i in (*range(467, 473), *range(488, 492))}  # 逆向きに置かれていたコマ(仕上がりの向きから確認)


def marks(group: str) -> list:
    """同じ group のテストは1つのワーカーにまとめる(中で複数のプロセスを使うため)"""
    return [
        pytest.mark.samples,
        pytest.mark.skipif("FILMSCAN135_SAMPLES" not in os.environ, reason="FILMSCAN135_SAMPLES がない"),
        pytest.mark.xdist_group(group),
    ]


def pool() -> ProcessPoolExecutor:
    """3つの組が同時に動いても、CPUを使い切らない数"""
    n = max(1, min(8, ((os.cpu_count() or 2) - 2) // 3))
    return ProcessPoolExecutor(n, initializer=cv2.setNumThreads, initargs=(1,))


def sample_folder() -> Path:
    return Path(os.environ["FILMSCAN135_SAMPLES"])


def expected() -> dict[str, dict[str, str]]:
    """参照実装の計測結果"""
    with open(REFERENCE / "計測結果.csv", encoding="utf-8-sig", newline="") as f:
        return {row["コマ"]: row for row in csv.DictReader(f)}


def manual_centers() -> dict[str, tuple[float, float]]:
    return json.loads((REFERENCE / "手動指定.json").read_text("utf8"))["center_px"]


def once(folder: Path, build):
    """いくつかの組のうち、最初に来たものだけが build を行い、ほかは結果を待つ"""
    result, error = folder / "done.pickle", folder / "failed"
    try:
        folder.mkdir()
    except FileExistsError:
        limit = time.monotonic() + 600
        while not result.exists():
            if error.exists() or time.monotonic() > limit:
                raise RuntimeError("ほかの組で、第1パスが失敗した") from None
            time.sleep(0.2)
        return pickle.loads(result.read_bytes())
    try:
        value = build()
        part = folder / "done.part"
        part.write_bytes(pickle.dumps(value))
        os.replace(part, result)
        return value
    except BaseException:
        error.touch()
        raise


class Samples:
    """全コマの第1パスとロール値。帯は大きいので、プロセス間で渡さずファイルに置く"""

    def __init__(self, tmp_path_factory, ex: ProcessPoolExecutor):
        root = tmp_path_factory.getbasetemp()
        if "PYTEST_XDIST_WORKER" in os.environ:
            root = root.parent  # ワーカーに共通の場所
        self.work = root / "first"
        known = expected()  # 期待値のない写真(検証用に後から加えたフィルム)は読まない
        paths = sorted(p for p in sample_folder().rglob("*.HEIC") if p.stem in known)
        done = once(self.work, lambda: list(ex.map(_first, [(p, self.work) for p in paths])))
        self.frames: dict[str, FrameAnalysis] = {a.path.stem: a for a in done}  # strip は None
        self.rolls_of: dict[str, list[str]] = defaultdict(list)
        for a in done:
            self.rolls_of[a.path.parent.name].append(a.path.stem)
        self.rolls: dict[str, RollValues] = {
            k: compute_roll([self.frames[n] for n in v]) for k, v in self.rolls_of.items()}

    def roll(self, stem: str) -> RollValues:
        return self.rolls[self.frames[stem].path.parent.name]

    def manual_box(self, stem: str) -> FrameBox:
        """人が確かめた中心で判定した枠"""
        return _decide((self.work, stem, self.roll(stem), manual_centers()[stem])).box

    def decide_all(self, ex, centers=None, names=None):
        names = list(names or self.frames)
        jobs = [(self.work, n, self.roll(n), (centers or {}).get(n)) for n in names]
        return dict(zip(names, ex.map(_decide, jobs)))


def load(work: Path, stem: str) -> FrameAnalysis:
    return pickle.loads((work / stem).read_bytes())


def _first(job):
    path, work = job
    a = analyze(path)
    (work / path.stem).write_bytes(pickle.dumps(a))
    return without_strip(a)


def without_strip(a: FrameAnalysis) -> FrameAnalysis:
    return replace(a, strip=None)


def _decide(job):
    work, stem, roll, center = job
    return decide(load(work, stem), roll, FrameSettings(center_px=center))
