"""ハーフ判の検出: コマの並び、反り、切り口(設計書4.11、5.7)。写真は合成"""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from synth import half_scene, render

from filmscan135.core.models import Confidence, FilmMap, FrameSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging.film_end import cover_half_ends
from filmscan135.imaging.lattice import film_to_px, px_to_film
from filmscan135.imaging.names import frame_name, split_name
from filmscan135.imaging.pipeline import END_UNSEEN, OVERLAP, analyze, analyze_photo, decide, doubt_overlaps, move_edges
from filmscan135.imaging.roll import compute_roll
from filmscan135.imaging.row import Row, whole_frames
from filmscan135.imaging.strip import V0

HALF_W, MIDDLE = 17.4 / 2, (2.1 + 26.3) / 2


def write(folder, scene, name="IMG_1.png"):
    img = render(scene) if scene is not None else np.full((1300, 1920), 90, np.uint8)
    cv2.imencode(".png", img)[1].tofile(folder / name)
    return folder / name


def edges_px(m, b):
    v = (b.top.mid + b.bottom.mid) / 2
    return film_to_px(m, [(b.left.mid, v), (b.right.mid, v), (b.center, b.top.mid), (b.center, b.bottom.mid)])


def off(s, a, b, center):
    """正しい四辺とのずれ [mm]。写真の上で、辺と直角の向きに測る。左右と上下は、180度回した写真でも比べられるように並べる"""
    q = s.truth.to_px([(center - HALF_W, MIDDLE), (center + HALF_W, MIDDLE), (center, 2.1), (center, 26.3)])
    found = edges_px(a.map, b)
    lr, tb = sorted(found[:2, 0]), sorted(found[2:, 1])
    return np.abs(np.array([*lr, *tb]) - [*sorted(q[:2, 0]), *sorted(q[2:, 1])]) / s.ppm


def decided(found):
    roll = compute_roll(found)
    return roll, [decide(a, roll, FrameSettings()) for a in found]


# ---------------------------------------------------------------- 名前と座標


def test_names():
    assert frame_name("a.HEIC", 2) == "a.HEIC|2"
    assert split_name("a.HEIC|12") == ("a.HEIC", 12) and split_name("a.HEIC") == ("a.HEIC", None)


@pytest.mark.parametrize("curl", [(0.0, 0.0), (0.035, 3.0), (-0.03, -8.0)])
def test_curl_round_trip(curl):
    m = FilmMap(np.array([[32, 1, 900], [-1, 32, 200], [0, 0, 1.0]]), None, (-np.inf, np.inf), curl)
    q = np.array([(u, v) for u in (-28.0, -9.5, 3.0, 25.0) for v in (-3.0, 0.0, 2.1, 14.0, 26.3, 28.17)])
    np.testing.assert_allclose(px_to_film(m, film_to_px(m, q)), q, atol=1e-6)
    holes = q[(q[:, 1] == 0) | (q[:, 1] == 28.17)]
    np.testing.assert_allclose(film_to_px(m, holes), film_to_px(replace(m, curl=(0.0, 0.0)), holes), atol=1e-6)  # 送り穴は動かない


def test_whole_frames():
    row = Row(9.5, (0.0, 0.0), 1.0)
    assert np.allclose(whole_frames(row, (-29, 29), C.HALF), [-9.5, 9.5])
    assert np.allclose(whole_frames(row, (-29, 17.5), C.HALF), [-9.5, 9.5])  # 端が少し切れただけなら、使う
    assert np.allclose(whole_frames(row, (-29, 15), C.HALF), [-9.5])
    assert len(whole_frames(row, (-8, 7), C.HALF)) == 1  # 全体の写ったコマがなくても、1つは挙げる


# ---------------------------------------------------------------- 写真から


@pytest.mark.parametrize("change", [{}, {"lift": 0.0}, {"angle": 180}, {"angle": 1.5, "frame_center": 7.5},
                                    {"picture": (128.0, 8.0)}, {"tilt": (0.02, 0.01)}])
def test_two_frames(tmp_path, change):
    s = half_scene(**change)
    found = analyze_photo(write(tmp_path, s), C.HALF)
    assert [a.frame_id for a in found] == ["IMG_1.png|1", "IMG_1.png|2"] and {a.path.name for a in found} == {"IMG_1.png"}
    assert found[0].box0.center < found[1].box0.center and all(a.format == C.HALF for a in found)
    centers = [s.frame_center - 19, s.frame_center]
    if s.angle == 180:
        centers.reverse()
    _, results = decided(found)
    for a, d, c in zip(found, results, centers):
        assert d.confidence in (Confidence.HIGH, Confidence.ESTIMATED), d.reasons
        if not s.angle % 180:
            assert off(s, a, d.box, c).max() < 0.12
        assert d.box.width == pytest.approx(17.4, abs=0.45)  # 反りの小さい写真では、目安に引かれて少し短く測る
        assert d.turned == (s.angle == 180) or not d.turned


def test_photo_is_turned_as_a_whole(tmp_path):
    """1枚だけ180度回して置いたフィルム。同じ写真のコマは、必ず同じ向きになる"""
    base = dict(frame_center=10.7, frame_v=(2.5, 26.7))
    found = [a for i, angle in enumerate((0, 0, 180), 1)
             for a in analyze_photo(write(tmp_path, half_scene(angle=angle, **base), f"IMG_{i}.png"), C.HALF)]
    roll, results = decided(found)
    assert [d.turned for d in results] == [False] * 4 + [True] * 2
    assert roll.turned == ("IMG_3.png|1", "IMG_3.png|2")
    s = half_scene(angle=180, **base)
    assert off(replace(s, frame_v=(2.5, 26.7)), found[4], results[4].box, 10.7)[:2].max() < 0.12


def test_drift_is_not_a_turn(tmp_path):
    """上下の余白が、巻き取りに連れて少しずつずれる。向きが違うとはみなさない"""
    found = [a for i, top in enumerate((1.95, 2.35, 2.35), 1)
             for a in analyze_photo(write(tmp_path, half_scene(frame_v=(top, top + 24.2)), f"IMG_{i}.png"), C.HALF)]
    roll, results = decided(found)
    assert roll.turned == () and not any(d.turned for d in results)


def test_one_frame(tmp_path):
    """1枚に1コマの写真。隣のコマは、端しか写っていない"""
    s = half_scene(size=(960, 1300), frame_center=0.5)
    a, = analyze_photo(write(tmp_path, s), C.HALF)
    _, (d,) = decided([a])
    assert a.frame_id == "IMG_1.png|1" and off(s, a, d.box, 0.5).max() < 0.12


def test_roll_of_half_frames(tmp_path):
    """何枚かあれば、コマ長と並びがそろい、自動で決まる"""
    found = [a for i, c in enumerate((9.5, 9.4, 9.6), 1)
             for a in analyze_photo(write(tmp_path, half_scene(frame_center=c), f"IMG_{i}.png"), C.HALF)]
    roll, results = decided(found)
    assert roll.n_frames == 6 and roll.width == pytest.approx(17.4, abs=0.1) and roll.phi is not None
    assert {d.confidence for d in results} == {Confidence.HIGH}


def test_cut_film(tmp_path):
    """右の端で切れたフィルム。切り口の外は、コマとみなさない"""
    found = analyze_photo(write(tmp_path, half_scene(ends=(-np.inf, 19.3))), C.HALF)
    assert len(found) == 2 and found[1].film[1] - found[1].box0.right.pos == pytest.approx(1.1, abs=0.3)
    _, results = decided(found)
    assert off(half_scene(), found[0], results[0].box, -9.5).max() < 0.15
    found = analyze_photo(write(tmp_path, half_scene(ends=(-np.inf, 0.6)), "IMG_2.png"), C.HALF)
    assert len(found) == 1


@pytest.mark.parametrize("center, end", [(16.0, 6.0), (14.0, 4.0), (12.0, 2.0)])
def test_end_of_the_film(tmp_path, center, end):
    """フィルムの末尾。写真の半分より広くフィルムの外が写っていても、残っているコマを見つける"""
    s = half_scene(frame_center=center, ends=(end, np.inf))
    a, = analyze_photo(write(tmp_path, s), C.HALF)
    _, (d,) = decided([a])
    assert off(s, a, d.box, center).max() < 0.15 and d.confidence is not Confidence.REVIEW


def tight(margin, side=0.0, **change):
    """孔の中心から margin [mm] 外までしか写っていない写真。side で上下にずらす"""
    return half_scene(size=(1920, round((C.ROW_GAP + 2 * margin) * 32)), offset_mm=(0.0, side), **change)


@pytest.mark.parametrize("margin, side", [(2.2, 0.0), (6.0, 4.2), (6.0, -4.2)], ids=["両側とも少し", "片側だけ", "反対側だけ"])
def test_film_end_with_little_rebate(tmp_path, margin, side):
    """送り穴の外側の余白が、一部か片側しか写っていなくても、写っている所だけで切り口を見つける"""
    s = tight(margin, side, ends=(-np.inf, 3.0))
    a, = analyze_photo(write(tmp_path, s), C.HALF)
    cut, true = film_to_px(a.map, [(a.film_mid[1], MIDDLE)])[0], s.truth.to_px([(3.0, MIDDLE)])[0]
    assert abs(cut[0] - true[0]) / s.ppm < 0.1 and a.film[0] == -np.inf and a.unsure == ()


@pytest.mark.parametrize("end", [3.0, 17.5, 18.9])
def test_film_end_without_rebate(tmp_path, end):
    """余白が両側とも写っていなければ、切り口かコマの間かを決められない。そこにかかる枠は要確認にする"""
    found = analyze_photo(write(tmp_path, tight(1.8, ends=(-np.inf, end))), C.HALF)
    _, (first, last) = decided(found)
    assert last.confidence is Confidence.REVIEW and END_UNSEEN in last.reasons
    assert END_UNSEEN not in first.reasons and off(tight(1.8), found[0], first.box, -9.5).max() < 0.12


def shaded(scene, sides, gray, margin=1.8):
    """孔の中心から margin [mm] より外を、ホルダーなどで隠した写真。sides: 隠す側(0 = 上、1 = 下)"""
    img = render(scene).copy()
    top, bottom = (int(scene.truth.to_px([(0, v)])[0][1]) for v in (-margin, C.ROW_GAP + margin))
    for side in sides:
        img[(slice(None, top), slice(bottom, None))[side]] = gray
    return img


@pytest.mark.parametrize("gray", [6, 20, 90])
@pytest.mark.parametrize("end", [17.0, 17.5, 19.0])
def test_film_end_under_a_holder(tmp_path, end, gray):
    """送り穴の外側が両側とも隠れて暗く写っていれば、写っていないのと同じく要確認にする"""
    p = tmp_path / "IMG_1.png"
    cv2.imencode(".png", shaded(half_scene(ends=(-np.inf, end)), (0, 1), gray))[1].tofile(p)
    found = analyze_photo(p, C.HALF)
    _, (first, last) = decided(found)
    assert last.confidence is Confidence.REVIEW and END_UNSEEN in last.reasons
    assert END_UNSEEN not in first.reasons and off(half_scene(), found[0], first.box, -9.5).max() < 0.12


@pytest.mark.parametrize("side", [0, 1])
def test_film_end_with_one_side_hidden(tmp_path, side):
    """片側だけ隠れていれば、見えている側で切り口を見つける"""
    s, p = half_scene(ends=(-np.inf, 3.0)), tmp_path / "IMG_1.png"
    cv2.imencode(".png", shaded(s, (side,), 20))[1].tofile(p)
    a, = analyze_photo(p, C.HALF)
    cut, true = film_to_px(a.map, [(a.film_mid[1], MIDDLE)])[0], s.truth.to_px([(3.0, MIDDLE)])[0]
    assert abs(cut[0] - true[0]) / s.ppm < 0.1 and a.film[0] == -np.inf and a.unsure == ()


def test_no_doubt_without_a_bright_place(tmp_path):
    """余白が写っていなくても、透過光なみに明るい所がなければ、疑わない"""
    found = analyze_photo(write(tmp_path, tight(1.8)), C.HALF)
    _, results = decided(found)
    assert len(found) == 2 and all(d.confidence is not Confidence.REVIEW for d in results)


@pytest.mark.parametrize("shift, doubted", [(-1.0, False), (-3.0, True), (-20.0, True)])
def test_overlapping_frames(tmp_path, shift, doubted):
    """同じ写真の枠が近すぎれば、両方とも要確認にする。並びが入れ替わっていても同じ"""
    items = analyze_photo(write(tmp_path, half_scene()), C.HALF)
    _, (first, last) = decided(items)
    last = replace(last, box=move_edges(last.box, {"L": shift, "R": shift}))
    done = doubt_overlaps(items, {a.frame_id: d for a, d in zip(items, (first, last))})
    assert [d.confidence is Confidence.REVIEW and d.reasons[-1] == OVERLAP for d in done.values()] == [doubted] * 2
    assert [d.box for d in done.values()] == [first.box, last.box]


def test_photo_without_holes(tmp_path):
    a, = analyze_photo(write(tmp_path, None), C.HALF)
    assert a.frame_id == "IMG_1.png|1" and a.map is None and a.error and a.size == (1920, 1300)
    (tmp_path / "IMG_2.png").write_bytes(b"broken")
    a, = analyze_photo(tmp_path / "IMG_2.png", C.HALF)
    assert a.frame_id == "IMG_2.png|1" and a.size is None and a.error


def test_full_size_is_unchanged(tmp_path):
    """通常サイズは、1枚に1コマ。名前も、判型を加える前と同じ"""
    p = write(tmp_path, replace(half_scene(), frame_center=1.0, frame_w=36.9, frame_pitch=38.0, frame_v=(1.6, 26.45), lift=0.0))
    a, = analyze_photo(p, C.FULL)
    b = analyze(p)
    assert a.frame_id == b.frame_id == "IMG_1.png" and a.box0 == b.box0 and a.map.curl == (0.0, 0.0)


# ---------------------------------------------------------------- 切り口


def test_bright_gap_is_not_a_film_end():
    """コマの間は透過光なみに明るいが、送り穴の外の余白は暗い。切り口なら、余白まで明るい"""
    s = C.STRIP_PPM
    u = -29 + (np.arange(58 * s) + 0.5) / s
    v = V0 + (np.arange(round((C.ROW_GAP + 2 * -V0) * s)) + 0.5) / s
    x = np.full((len(v), len(u)), np.log(90.0), np.float32)
    x[np.ix_((v < 2) | (v > 26.4), np.ones(len(u), bool))] = np.log(140.0)
    gap = (np.abs(u - 19) < 0.8)
    x[np.ix_((v > 2) & (v < 26.4), gap)] = np.log(238.0)
    for row in (0, C.ROW_GAP):
        hole = np.abs((u + C.PITCH / 2) % C.PITCH - C.PITCH / 2) < C.HOLE_L / 2
        x[np.ix_(np.abs(v - row) < C.HOLE_W / 2, hole)] = np.log(245.0)
    _, film, _, unsure = cover_half_ends(x.copy(), -29.0, (-29.0, 29.0))
    assert film[1] > 28 and unsure == ()
    y = x.copy()
    y[(v < -1.7) | (v > C.ROW_GAP + 1.7)] = np.log(C.GRAY_MIN)  # 余白が写っていなければ、切り口かもしれない
    covered, film, _, unsure = cover_half_ends(y, -29.0, (-29.0, 29.0))
    assert covered is y and film == (-np.inf, np.inf) and unsure == (pytest.approx((18.2, 19.8), abs=0.1),)
    x[:, u > 18.3] = np.log(245.0)
    _, film, _, unsure = cover_half_ends(x.copy(), -29.0, (-29.0, 29.0))
    assert film[1] == pytest.approx(18.3, abs=0.3) and unsure == ()
