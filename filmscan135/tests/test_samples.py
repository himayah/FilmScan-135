"""実写76枚の回帰テスト(設計書11.2 A)。期待値は参照実装の 計測結果.csv"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pytest

from filmscan135.imaging.constants import LUMA_P3
from filmscan135.imaging.lattice import fit_lattice
from filmscan135.imaging.loader import encoded_gray, load_image

EXPECTED = Path(__file__).resolve().parents[2] / "AI処理結果_opus" / "計測結果.csv"

pytestmark = [
    pytest.mark.samples,
    pytest.mark.skipif("FILMSCAN135_SAMPLES" not in os.environ, reason="FILMSCAN135_SAMPLES がない"),
    pytest.mark.xdist_group("samples"),
]


def _analyze(path: Path):
    cv2.setNumThreads(1)
    rgb, luma = load_image(path)
    return path.stem, luma, fit_lattice(encoded_gray(rgb))[1]


@pytest.fixture(scope="module")
def results():
    paths = sorted(Path(os.environ["FILMSCAN135_SAMPLES"]).rglob("*.HEIC"))
    with ProcessPoolExecutor(min(8, max(1, (os.cpu_count() or 2) - 1))) as pool:
        return {stem: (luma, info) for stem, luma, info in pool.map(_analyze, paths)}


@pytest.fixture(scope="module")
def expected():
    with open(EXPECTED, encoding="utf-8-sig", newline="") as f:
        return {row["コマ"]: row for row in csv.DictReader(f)}


def test_all_frames(results, expected):
    assert len(expected) == 76
    assert results.keys() == expected.keys()


def test_lattice_matches_reference(results, expected):
    different = []
    for stem, (_, info) in results.items():
        e = expected[stem]
        got = (info.n_holes, info.row_shift, round(info.rms_h_mm, 3), round(info.rms_mm, 3), round(info.px_per_mm, 1))
        want = (int(e["孔数"]), int(e["列ずれ補正"]), float(e["射影のみ残差mm"]), float(e["反り補正後残差mm"]),
                float(e["px_per_mm"]))
        if got != want:
            different.append((stem, got, want))
    assert not different


def test_row_shift_frames(results):
    assert {s: i.row_shift for s, (_, i) in results.items() if i.row_shift} == {"IMG_0454": -1, "IMG_0469": 1}


def test_all_are_display_p3(results):
    assert {luma for luma, _ in results.values()} == {LUMA_P3}
