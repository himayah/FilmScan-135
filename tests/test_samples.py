"""実写76枚の回帰テスト(設計書11.2 A)と、向き・位相を変えた模擬(11.1)。期待値は参照実装の 計測結果.csv"""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
import samples
from samples import TURNED, load

from filmscan135.core.models import Confidence, EdgeSource, FrameBox, FrameSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging import pipeline
from filmscan135.imaging.film_end import cover_film_ends
from filmscan135.imaging.frame_finder import coarse, refine_lr
from filmscan135.imaging.lattice import film_to_px, wrap
from filmscan135.imaging.loader import load_image
from filmscan135.imaging.pipeline import candidates, decide
from filmscan135.imaging.roll import compute_roll, mixed_film

pytestmark = samples.marks("samples")

HIGH, ESTIMATED, REVIEW = Confidence.HIGH, Confidence.ESTIMATED, Confidence.REVIEW
SOURCES = {"測定": EdgeSource.MEASURED, "推定": EdgeSource.INFERRED, "ロール値": EdgeSource.ROLL,
           "仮置き": EdgeSource.PLACEHOLDER}
SIDES = {"L": "left", "R": "right", "T": "top", "B": "bottom"}
KANJI = {"L": "左", "R": "右", "T": "上", "B": "下"}  # 弓と傾きの列名


@pytest.fixture(scope="module")
def ex():
    with samples.pool() as p:
        yield p


@pytest.fixture(scope="module")
def data(ex, tmp_path_factory):
    return samples.Samples(tmp_path_factory, ex)


@pytest.fixture(scope="module")
def auto(data, ex):
    return data.decide_all(ex)


@pytest.fixture(scope="module")
def manual(data, ex):
    """0516 だけは、中心を手で指定した結果(計測結果.csv と同じ条件)"""
    return data.decide_all(ex, samples.manual_centers())


@pytest.fixture(scope="module")
def expected():
    return samples.expected()


def test_all_frames(data, expected):
    assert len(expected) == 76
    assert data.frames.keys() == expected.keys()
    assert not [n for n, a in data.frames.items() if a.error]


def test_lattice_matches_reference(data, expected):
    different = []
    for n, a in data.frames.items():
        e, i = expected[n], a.lattice
        got = (i.n_holes, i.row_shift, round(i.rms_h_mm, 3), round(i.rms_mm, 3), round(i.px_per_mm, 1))
        want = (int(e["孔数"]), int(e["列ずれ補正"]), float(e["射影のみ残差mm"]), float(e["反り補正後残差mm"]),
                float(e["px_per_mm"]))
        if got != want:
            different.append((n, got, want))
    assert not different


def test_no_film_end_in_these_photos(data):
    """76枚には切り口が写っていない。明るい像や送り穴を、切り口と間違えないこと"""
    assert not [n for n, a in data.frames.items() if np.isfinite(a.film).any()]


def test_row_shift_frames(data):
    assert {n: a.lattice.row_shift for n, a in data.frames.items() if a.lattice.row_shift} == {
        "IMG_0454": -1, "IMG_0469": 1}


def test_all_are_display_p3(data, ex):
    assert set(ex.map(_luma, [a.path for a in data.frames.values()])) == {C.LUMA_P3}


def _luma(path):
    return load_image(path)[1]


def test_edges_match_reference(manual, expected):
    far = []
    for n, d in manual.items():
        for k, side in SIDES.items():
            e = getattr(d.box, side)
            diff = (e.mid if k in "LR" else e.mean) - float(expected[n][f"{k}_mm"])
            if abs(diff) > 0.02 or abs(e.score - float(expected[n][f"{k}_得点"])) > 0.01:
                far.append((n, k, diff, e.score))
    assert not far


def test_curves_match_reference(manual, expected):
    """辺の中央だけでなく、端の位置・傾き・弓なりも同じ。傾きと弓は0.05刻みなので、0.02以内なら同じ刻みを選んでいる"""
    far = []
    for n, d in manual.items():
        for k, side in SIDES.items():
            e, row = getattr(d.box, side), expected[n]
            bow, tilt = float(row[f"{KANJI[k]}の弓mm"]), float(row[f"{KANJI[k]}の傾きmm"])
            pos = float(row[f"{k}_mm"]) - bow * (1 if k in "LR" else 2 / 3)
            diff = np.array([e.pos - pos, e.tilt - tilt, e.bow - bow])
            if np.abs(diff).max() > 0.02:
                far.append((n, k, diff))
    assert not far


def test_judgement_matches_reference(manual, expected):
    different = []
    for n, d in manual.items():
        e = expected[n]
        why = [w.split("(0.")[0] for w in e["理由"].split(" / ")]  # 参照実装は、得点差の数値も付ける
        got = (d.confidence.value, d.turned, [getattr(d.box, s).source for s in SIDES.values()], list(d.reasons))
        want = (e["確信度"].lower(), e["逆向き"] == "True", [SOURCES[e[f"{k}_由来"]] for k in SIDES],
                [] if why == ["四辺とも整合"] else why)
        if got != want:
            different.append((n, got, want))
    assert not different


def test_counts_and_turned_frames(auto, data):
    assert Counter(d.confidence for d in auto.values()) == {HIGH: 51, ESTIMATED: 8, REVIEW: 17}
    assert {n for n, d in auto.items() if d.turned} == TURNED
    assert auto["IMG_0516"].confidence is REVIEW
    assert not any(mixed_film(r) for r in data.rolls.values())


# ---------------------------------------------------------------- 人工の切り口

ENDS = ((0.3, 0), (0.45, 0.25), (0.6, 0), (0.9, 0.25))  # 縁から切り口までと、切り口の傾き。もっと多くの条件は 検証/切り口の確認.py


def _cut_end(job):
    """正しい縁の外側に切り口を付け、第1パスからやり直す"""
    work, stem, roll = job
    a = load(work, stem)
    true = decide(a, roll, FrameSettings()).box
    strip = a.strip.astype(np.float32)
    level = np.median([strip[:, (np.abs(wrap(_u(a))) < 0.5)][r] for r in (180, 1307)])  # 送り穴の中の明るさ
    v = np.linspace(-1.6, 1.6, len(strip))[:, None]  # コマの高さで ±1
    out = []
    for side, edge in ((-1, true.left.mid), (1, true.right.mid)):
        for distance, slant in ENDS:
            x = side * (_u(a)[None] - edge) - distance - slant * v  # 切り口から外への距離
            if (x[len(x) // 2] > 0).sum() < 20:
                continue  # 切り口の外がほとんど写らない
            cut = np.where(x > 0, level, strip - 0.1 * ((x > -0.12) & (x <= 0)))
            cut = np.where(strip < C.END_DARK, strip, cut).astype(np.float32)
            covered, film, film_mid = cover_film_ends(cut, a.u0, a.visible)
            ways = []
            for s, ends, mid in ((covered, film, film_mid), (cut, a.film, a.film_mid)):  # 対策あり / なし
                b = _solo(replace(a, strip=s, film=ends, film_mid=mid))
                d = decide(b, roll, FrameSettings())
                ways.append((d.confidence, _lr_error(d.box, true.left.mid, true.right.mid)))
            found = tuple(np.isfinite(film)) == ((True, False) if side < 0 else (False, True))
            out.append((stem, side, distance, slant, found, *ways))
    return out


def _u(a):
    return a.u0 + (np.arange(a.strip.shape[1]) + 0.5) / C.STRIP_PPM


def test_film_end_is_not_taken_for_an_edge(data, auto, ex):
    """縁の外0.3〜0.9mmに切り口を付けても、誤った枠が確認なしで通らない(設計書4.3)"""
    names = [n for n, d in auto.items() if d.confidence is HIGH][::3]
    done = [x for r in ex.map(_cut_end, [(data.work, n, data.roll(n)) for n in names]) for x in r]
    assert len(done) > 120
    assert not [x[:4] for x in done if not x[4]]  # 切り口を、付けた側だけに見つける

    def passed(k):
        return [x for x in done if x[k][0] is not REVIEW and round(x[k][1], 3) > 0.3]

    assert len(passed(6)) > 40  # この試験が、誤る条件を作れていること
    assert not passed(5), [(*x[:4], x[5]) for x in passed(5)]
    assert sum(x[5][0] is REVIEW for x in done) < len(done) * 0.15


# ---------------------------------------------------------------- 位相の狂い、置いた向き


def _lr_error(box: FrameBox, left: float, right: float) -> float:
    return max(abs(box.left.mid - left), abs(box.right.mid - right))


def _wrong_phase(job):
    work, stem, roll = job
    a = load(work, stem)
    true = decide(a, roll, FrameSettings()).box
    out = []
    for error in np.arange(0, C.PITCH, 0.25):
        d = decide(a, replace(roll, phi=(roll.phi + error) % C.PITCH), FrameSettings())
        out.append((stem, float(error), d.confidence, _lr_error(d.box, true.left.mid, true.right.mid)))
    return out


def test_wrong_phase_is_never_trusted(data, auto, ex):
    """ロールの位相をわざとずらす。0.3mmを超えて誤ったコマは、すべて要確認になる"""
    names = [n for n, d in auto.items() if d.confidence is HIGH][::3]
    done = [x for r in ex.map(_wrong_phase, [(data.work, n, data.roll(n)) for n in names]) for x in r]
    assert len(done) == 17 * 19
    wrong = [x for x in done if x[3] > 0.3]
    assert len(wrong) > 100  # この試験が、誤る条件を作れていること
    assert not [x for x in wrong if x[2] is not REVIEW]


# 位相の違うカメラと、フィルムを180度回して置いたコマを、帯をずらす・回すことで模擬する(検証/向きと写真端の確認.py と同じ条件)
SIMULATIONS = [(d, False) for d in (0, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 1.6, -1.6, 2.3)]
SIMULATIONS += [(d, True) for d in (0, 0.6, 1.0, 1.6)]  # True=1枚おきに回す


@contextmanager
def _moved(a, shift: float, flip: bool):
    """像だけを長手方向に shift [mm] 動かし、flip ならフィルムごと180度回したコマ。

    帯を動かすと送り穴も一緒に動くので、上下辺で使わない列(孔の横)も同じだけ動かす
    """
    k = int(round(shift * C.STRIP_PPM))
    strip = np.full_like(a.strip, np.log(3.0))
    n = strip.shape[1]
    strip[:, max(k, 0):n + min(k, 0)] = a.strip[:, max(-k, 0):n - max(k, 0)]
    h = shift
    if flip:
        lo, hi = a.visible
        a, strip, h = replace(a, u0=-a.u1, u1=-a.u0, visible=(-hi, -lo)), strip[::-1, ::-1], -shift
    original = pipeline.refine_tb

    def refine_tb(x, u0, left, right, *rest):
        return original(x, u0 - h, left - h, right - h, *rest)

    pipeline.refine_tb = refine_tb
    try:
        yield replace(a, strip=strip)
    finally:
        pipeline.refine_tb = original


def _solo(a):
    """第1パスのうち、帯より後だけをやり直す"""
    x = a.strip.astype(np.float32)
    c = coarse(x, a.u0, a.u1)
    left, right = refine_lr(x, a.u0, c.center, c.width)
    tb = pipeline.refine_tb(x, a.u0, left.mid, right.mid, C.FRAME_TOP, C.FRAME_BOTTOM, C.TB_RANGE_SOLO)
    return replace(a, coarse_c=c.center, coarse_margin=c.margin, box0=FrameBox(left, right, *tb))


def _amount(stem, distance):
    return -distance if stem in TURNED else distance  # もともと逆向きのコマは、像も逆へ動く


def _simulate_first(job):
    work, stem, odd = job
    a = load(work, stem)
    out = []
    for distance, alternate in SIMULATIONS:
        with _moved(a, _amount(stem, distance), alternate and odd) as b:
            out.append(samples.without_strip(_solo(b)))
    return out


def _simulate_second(job):
    work, stem, odd, solos, rolls, true = job
    a = load(work, stem)
    out = []
    for (distance, alternate), solo, roll in zip(SIMULATIONS, solos, rolls):
        shift, flip = _amount(stem, distance), alternate and odd
        left, right = true.left.mid + shift, true.right.mid + shift
        top, bottom = true.top.mean, true.bottom.mean
        if flip:
            left, right, top, bottom = -right, -left, C.ROW_GAP - bottom, C.ROW_GAP - top
        with _moved(a, shift, flip) as b:
            b = replace(solo, strip=b.strip)
            d = decide(b, roll, FrameSettings())
            lr = _lr_error(d.box, left, right)
            tb = max(abs(d.box.top.mean - top), abs(d.box.bottom.mean - bottom))
            after = 0.0
            if lr > 0.3:  # 一番近い候補へ、手で動かしたとき
                u = min(candidates(b, roll, d), key=lambda x: abs(x - (left + right) / 2))
                px = film_to_px(b.map, [[u, C.ROW_GAP / 2]])[0]
                after = _lr_error(decide(b, roll, FrameSettings(center_px=tuple(px))).box, left, right)
        out.append((stem, d.confidence, d.turned, lr, tb, after))
    return out


@pytest.fixture(scope="module")
def simulated(data, auto, ex):
    names = list(data.frames)
    odd = {n: i % 2 == 1 for i, n in enumerate(n for v in data.rolls_of.values() for n in v)}
    first = dict(zip(names, ex.map(_simulate_first, [(data.work, n, odd[n]) for n in names])))
    rolls = {k: [compute_roll([first[n][i] for n in v]) for i in range(len(SIMULATIONS))]
             for k, v in data.rolls_of.items()}
    jobs = [(data.work, n, odd[n], first[n], rolls[data.frames[n].path.parent.name], auto[n].box) for n in names]
    second = list(ex.map(_simulate_second, jobs))
    return odd, rolls, [[r[i] for r in second] for i in range(len(SIMULATIONS))]


@pytest.mark.parametrize("i", range(len(SIMULATIONS)),
                         ids=[f"位相{d:+.1f}{'_1枚おきに回す' if t else ''}" for d, t in SIMULATIONS])
def test_other_cameras_and_turned_frames(simulated, data, auto, i):
    odd, rolls, results = simulated
    distance, alternate = SIMULATIONS[i]
    count = Counter(r[1] for r in results[i])
    assert abs(count[HIGH] - 51) <= 3, count
    assert not any(mixed_film(v[i]) for v in rolls.values())
    sure = [r for r in results[i] if auto[r[0]].confidence is HIGH]  # 正しい位置が分かっているコマ
    assert not [r for r in sure if r[3] > 0.3 and r[1] is not REVIEW]
    assert not [r for r in sure if r[5] > 0.3]  # 誤ったコマも、候補へ動かせば直る
    assert max(r[4] for r in sure) < 0.15
    # 置いた向き。1枚おきに回すと多数派が入れ替わることがあるので、フォルダごとに全体の反転を許す
    by_roll = {}
    for stem, _, turned, *_ in sure:
        by_roll.setdefault(data.frames[stem].path.parent.name, []).append(
            turned == ((stem in TURNED) != (alternate and odd[stem])))
    assert all(all(v) or not any(v) for v in by_roll.values()), by_roll

