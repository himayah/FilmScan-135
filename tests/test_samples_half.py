"""実写のハーフ判28枚(設計書11.5)。期待値は、枠を拡大して目で確かめたときの検出結果

    .venv\\Scripts\\python tests\\test_samples_half.py     # 期待値を作り直す。枠を目で確かめ直してから使うこと
"""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import samples

from filmscan135.core.models import FrameSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging.lattice import film_to_px
from filmscan135.imaging.loader import list_images
from filmscan135.imaging.pipeline import analyze_photo, decide, doubt_overlaps
from filmscan135.imaging.roll import compute_roll

pytestmark = samples.marks("samples_half")

EXPECTED = Path(__file__).with_name("half_frames.json")
TOL = 0.1  # 期待値との差の上限 [mm]。目で確かめた細かさ


def _edges(a, b) -> list[list[float]]:
    """四辺(L、R、T、B)の中央の、元画像での位置"""
    v = (b.top.mid + b.bottom.mid) / 2
    q = film_to_px(a.map, [(b.left.mid, v), (b.right.mid, v), (b.center, b.top.mid), (b.center, b.bottom.mid)])
    return np.round(q, 1).tolist()


def results(folder: str, ex) -> tuple[dict, dict]:
    """コマごとの (確信度と四辺)、px/mm"""
    paths = list_images(samples.sample_folder() / folder)
    items = [a for found in ex.map(partial(analyze_photo, fmt=C.HALF), paths) for a in found]
    roll = compute_roll(items)
    done = doubt_overlaps(items, {a.frame_id: decide(a, roll, FrameSettings()) for a in items})
    assert not any(d.turned for d in done.values())  # どちらのフィルムも、1つの向きに置いてある
    return ({a.frame_id: {"confidence": done[a.frame_id].confidence.value, "edges_px": _edges(a, done[a.frame_id].box)}
             for a in items}, {a.frame_id: a.lattice.px_per_mm for a in items})


@pytest.mark.parametrize("folder", ["fs008", "fs009"])
def test_every_frame(folder):
    if not (samples.sample_folder() / folder).is_dir():
        pytest.skip(f"{folder} がない")
    expected = json.loads(EXPECTED.read_text("utf8"))[folder]
    with samples.pool() as ex:
        found, scale = results(folder, ex)
    assert list(found) == list(expected)
    assert {n: x["confidence"] for n, x in found.items()} == {n: x["confidence"] for n, x in expected.items()}
    for n, x in found.items():
        assert np.abs(np.subtract(x["edges_px"], expected[n]["edges_px"])).max() / scale[n] < TOL, n


if __name__ == "__main__":
    with samples.pool() as ex:
        made = {f: results(f, ex)[0] for f in ("fs008", "fs009")}
    lines = [f' "{f}": {{\n' + ",\n".join(f'  "{n}": {json.dumps(x)}' for n, x in frames.items()) + "\n }" for f, frames in made.items()]
    EXPECTED.write_text("{\n" + ",\n".join(lines) + "\n}\n", "utf8")
