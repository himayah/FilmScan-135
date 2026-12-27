"""実写76枚の書き出し(設計書11.2 A の階調・仕上がり・回転、11.1 のプレビュー)。期待値は参照実装の 計測結果.csv と positive/"""

import json
import shutil

import cv2
import numpy as np
import pytest
import samples
from PIL import Image
from samples import REFERENCE

from filmscan135 import cli
from filmscan135.core.models import ToneSettings
from filmscan135.imaging.render import auto_turns, finish, load_linear, make_display_strip, render_export, render_full, render_preview
from filmscan135.imaging.saver import taken_at
from filmscan135.imaging.tone import measure_tone

pytestmark = samples.marks("samples_export")
AUTO = ToneSettings()


def _shrink(x, size):
    return cv2.resize(x, size, interpolation=cv2.INTER_AREA)


def _render(job):
    a, box, mirror, turns, check_export = job
    strip = make_display_strip(a.path, a)
    p = measure_tone(strip, box)
    lin = load_linear(a.path)[1]
    full = render_full(lin, a, box, p, AUTO, False)
    final = finish(full, mirror, turns)
    with Image.open(REFERENCE / "positive" / f"{a.path.stem}.jpg") as im:
        ref = np.asarray(im).astype(np.float32)
    k = 1000 / max(ref.shape)
    size = round(ref.shape[1] * k), round(ref.shape[0] * k)
    diff = np.abs(_shrink(final * 255, size) - _shrink(ref, size)).mean() if ref.shape == final.shape else np.inf
    preview = []
    for perforation in (False, True):
        big = render_full(lin, a, box, p, AUTO, True) if perforation else full
        small = render_preview(strip, box, p, AUTO, perforation, 1040)
        preview.append(float(np.abs(_shrink(big, small.shape[::-1]) - small).mean() * 255))
    same = np.array_equal(full, render_export(a.path, a, box, AUTO, False)) if check_export else None
    return p, float(diff), preview, same


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    manual = json.loads((REFERENCE / "手動指定.json").read_text("utf8"))
    with samples.pool() as ex:
        data = samples.Samples(tmp_path_factory, ex)
        auto, centers = data.decide_all(ex), samples.manual_centers()
        decided = auto | data.decide_all(ex, centers, centers)
        turns = {n: manual["quarter_turns"].get(n, auto_turns(d)) for n, d in auto.items()}
        jobs = [(a, decided[n].box, manual["mirror"].get(a.path.parent.name, False), turns[n], i % 8 == 0)
                for i, (n, a) in enumerate(data.frames.items())]
        return turns, dict(zip(data.frames, ex.map(_render, jobs)))


def test_turns_match_reference(rendered):
    assert rendered[0] == {n: int(e["回転"]) for n, e in samples.expected().items()}


def test_tone_matches_reference(rendered):
    different = []
    for n, e in samples.expected().items():
        p = rendered[1][n][0]
        diff = np.array([p.lo - float(e["濃度下限"]), p.hi - float(e["濃度上限"]), p.gamma - float(e["ガンマ"])])
        if np.abs(diff).max() > 0.01 or (p.surface is not None) != (e["平坦化"] == "True"):
            different.append((n, diff))
    assert not different


def test_positive_matches_reference(rendered):
    assert len(rendered[1]) == 76
    assert not {n: r[1] for n, r in rendered[1].items() if r[1] > 1}


def test_export_equals_separate_steps(rendered):
    same = [r[3] for r in rendered[1].values() if r[3] is not None]
    assert len(same) == 10 and all(same)


def test_preview_matches_export(rendered):
    """0493 はほぼ未露光で、像がなく粒子だけなので、粒子の細かい違いが3をわずかに超える(参照実装の方式でも同じ)"""
    over = {n: r[2] for n, r in rendered[1].items() if max(r[2]) > 3}
    assert set(over) <= {"IMG_0493"}
    assert all(max(v) < 3.5 for v in over.values())


def test_cli_with_heic(tmp_path, local_data):
    source = sorted((samples.sample_folder() / "fs003").glob("*.HEIC"))[5:8]
    for p in source:
        shutil.copy(p, tmp_path)
    assert cli.main([str(tmp_path), "--jobs", "3", "--include-unreviewed"]) == 0
    out = sorted((tmp_path / "positive").iterdir())
    assert [p.name for p in out] == [f"{p.stem}_positive.jpg" for p in source]
    for p, q in zip(source, out):
        assert taken_at(p) and taken_at(q) == taken_at(p)
        with Image.open(q) as im:
            assert not im.getexif().get_ifd(0x8825)  # 位置情報を写さない
