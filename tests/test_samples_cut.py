"""コマの端の近くで切った写真(設計書11.1「端が写っていない」)。写っていない縁が、確認なしで通らないこと"""

from collections import Counter

import numpy as np
import pytest
import samples

from filmscan135.core.exceptions import LatticeError
from filmscan135.core.models import Confidence, FrameSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging.lattice import film_to_px, px_to_film
from filmscan135.imaging.loader import encoded_gray, load_rgb
from filmscan135.imaging.pipeline import _analyze, decide

pytestmark = samples.marks("samples_cut")

REVIEW, FAILED = Confidence.REVIEW, Confidence.FAILED
ONE_SIDE = (-2, -1, -0.5, -0.2, 0, 0.3, 0.5, 1.5)  # 縁から切る位置まで [mm]。負は余白、正は欠け
CASES = [(None, c) for c in ONE_SIDE] + [(c, None) for c in ONE_SIDE] + [(-1, -1), (1, 1), (2.5, 2.5)]


def _cut(job):
    a, roll, true, left, right = job
    gray = encoded_gray(load_rgb(a.path))
    axis = 1 if a.lattice.vertical else 0  # 長手方向が、画像の縦か横か
    keep = [0, gray.shape[1 - axis]]

    def at(u):
        return film_to_px(a.map, [[u, C.ROW_GAP / 2]])[0, axis]

    increasing = at(5) > at(0)
    for c, u, sign in ((left, true.left.mid, 1), (right, true.right.mid, -1)):
        if c is not None:
            p = int(round(at(u + sign * c)))
            if (sign > 0) == increasing:
                keep[0] = max(keep[0], p)
            else:
                keep[1] = min(keep[1], p)
    part = gray[keep[0]:keep[1]] if axis else gray[:, keep[0]:keep[1]]
    try:
        b = _analyze(a.path, np.ascontiguousarray(part))
    except LatticeError:
        return a.path.stem, FAILED, 0.0
    box = decide(b, roll, FrameSettings())
    origin = [0, keep[0]] if axis else [keep[0], 0]
    found = [px_to_film(a.map, film_to_px(b.map, [[e.mid, C.ROW_GAP / 2]]) + origin)[0, 0]
             for e in (box.box.left, box.box.right)]
    return a.path.stem, box.confidence, max(abs(found[0] - true.left.mid), abs(found[1] - true.right.mid))


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    with samples.pool() as ex:
        data = samples.Samples(tmp_path_factory, ex)
        auto = data.decide_all(ex)
        names = [n for n, d in auto.items() if d.confidence is Confidence.HIGH][::4]
        assert len(names) == 13
        jobs = [(data.frames[n], data.roll(n), auto[n].box, *c) for c in CASES for n in names]
        done = list(ex.map(_cut, jobs))
    return {c: done[i * len(names):(i + 1) * len(names)] for i, c in enumerate(CASES)}


@pytest.mark.parametrize("case", CASES, ids=[f"左{a}_右{b}" for a, b in CASES])
def test_cut_edge_is_never_trusted(results, case):
    r = results[case]
    assert not [x for x in r if x[2] > 0.3 and x[1] not in (REVIEW, FAILED)]
    missing = max(c for c in case if c is not None)
    if missing >= 0.5:  # 縁が写真の外にある
        assert {x[1] for x in r} <= {REVIEW, FAILED}


def test_cutting_makes_errors(results):
    """この試験が、誤る条件を作れていること"""
    assert sum(x[2] > 0.3 for r in results.values() for x in r) > 20


def test_enough_margin(results):
    """2mmの余白があれば、ほとんどは要確認にならない(1章の撮影の条件)"""
    count = Counter(x[1] for c in ((None, -2), (-2, None)) for x in results[c])
    assert count[REVIEW] + count[FAILED] <= 0.2 * count.total(), count
