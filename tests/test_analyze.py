"""合成写真から枠まで(設計書4.3〜4.7、11.1)。写真 → 格子 → 帯 → 枠 を通して確かめる"""

from pathlib import Path

import cv2
import numpy as np
import pytest
import synth
from PIL import Image
from synth import Scene

from filmscan135.core.models import Confidence, EdgeSource, FrameSettings
from filmscan135.imaging.lattice import film_to_px, fit_lattice, px_to_film
from filmscan135.imaging.pipeline import analyze, decide
from filmscan135.imaging.roll import compute_roll
from filmscan135.imaging.strip import u_range, visible_range

BENT = dict(tilt=(0.02, -0.015), curl_mm=0.25, bow_mm=0.3)
EDGES = ("left", "right", "top", "bottom")
SOFT = dict(picture=(124.0, 3.0))  # 薄めの像。濃い像は test_dense_picture で確かめる


def analyze_image(tmp_path: Path, img: np.ndarray, name: str = "a.png"):
    Image.fromarray(img).save(tmp_path / name, compress_level=1)
    return analyze(tmp_path / name)


def edge_errors(s: Scene, a, box, to_scene_px=None) -> np.ndarray:
    """四辺の中央の誤差 [mm]。to_scene_px は 元の写真の画素 → 解析した写真の画素"""
    truth = synth.true_edges(s, lambda q: px_to_film(a.map, q if to_scene_px is None else to_scene_px(q)))
    return np.abs([getattr(box, k).mid - truth[k] for k in EDGES])


@pytest.mark.parametrize("bent", [False, True], ids=["平ら", "反りと台形"])
@pytest.mark.parametrize("angle", [0, 3, 90, 180, 270])
def test_same_frame_in_any_direction(tmp_path, angle, bent):
    size = (1800, 2400) if angle in (90, 270) else (2400, 1800)
    s = Scene(size=size, angle=angle, light=0.1, **SOFT, **(BENT if bent else {}))
    a = analyze_image(tmp_path, synth.render(s))
    assert a.error is None and a.size == size and a.frame_id == "a.png"
    d = decide(a, compute_roll([a]), FrameSettings())
    assert d.confidence is Confidence.ESTIMATED  # 1枚だけでは、ロールの基準がない
    assert edge_errors(s, a, d.box).max() < 0.06


def test_bright_band_in_the_picture(tmp_path):
    """像の中に、コマの間のような明るく均一な帯があっても、36mm枠の両端を選ぶ"""
    s = Scene(clear_bands=((-9.0, -7.0), (6.0, 7.5)), **SOFT)
    a = analyze_image(tmp_path, synth.render(s))
    assert edge_errors(s, a, a.box0).max() < 0.06


def test_dense_picture(tmp_path):
    """濃い像。縁の得点が頭打ちで同点になっても、段差の一番大きい位置を選ぶ"""
    s = Scene()
    a = analyze_image(tmp_path, synth.render(s))
    assert edge_errors(s, a, a.box0).max() < 0.06


def test_bowed_edges(tmp_path):
    s = Scene(pinch_mm=0.3, **SOFT)
    a = analyze_image(tmp_path, synth.render(s))
    assert edge_errors(s, a, a.box0).max() < 0.06
    assert (a.box0.left.bow, a.box0.right.bow) == pytest.approx((0.3, -0.3), abs=0.051)
    # 四隅の寸法は、弓なりの影響を受けない
    assert a.box0.right.pos - a.box0.left.pos == pytest.approx(synth.FRAME_W, abs=0.1)


@pytest.fixture(scope="module")
def full_size():
    s = Scene(size=(4032, 3024), ppm=70, angle=1.5, **SOFT, **BENT)
    return s, synth.render(s)


@pytest.mark.parametrize("scale", [0.35, 0.5, 1.42, 2])
def test_scale(tmp_path, full_size, scale):
    s, img = full_size
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    f = np.array([small.shape[1] / img.shape[1], small.shape[0] / img.shape[0]])
    a = analyze_image(tmp_path, small)
    assert edge_errors(s, a, a.box0, lambda q: (q + 0.5) * f - 0.5).max() < 0.1


@pytest.mark.parametrize("phi", [1.0, 2.2])
def test_roll_with_turned_frames(tmp_path, phi):
    """一部のコマを180度回して置いたロール。上下辺の位置も、規格の中央からずらしておく"""
    turned = {1, 4}
    items, scenes = [], []
    for i in range(6):
        s = Scene(size=(1920, 1300), ppm=32, angle=180 if i in turned else 0, frame_center=phi + (i % 3 - 1) * 0.1,
                  frame_v=(1.52, 26.35), **SOFT)
        scenes.append(s)
        items.append(analyze_image(tmp_path, synth.render(s), f"{i}.png"))
    r = compute_roll(items)
    assert r.turned == ("1.png", "4.png") and r.mixed == () and r.n_frames == 6
    for i, (s, a) in enumerate(zip(scenes, items)):
        d = decide(a, r, FrameSettings())
        assert (d.confidence, d.turned) == (Confidence.HIGH, i in turned)
        assert edge_errors(s, a, d.box).max() < 0.06


def test_visible_range(tmp_path):
    """傾いた写真では、コマの高さ全体が写っている範囲は、中央で測った範囲より狭い"""
    s = Scene(angle=5)
    img = synth.render(s)
    m, _ = fit_lattice(img)
    (u0, u1), (lo, hi) = u_range(m, img.shape), visible_range(m, img.shape)
    assert u0 < lo < hi < u1
    h, w = img.shape
    for u, inside in ((lo + 0.1, True), (lo - 0.1, False), (hi - 0.1, True), (hi + 0.1, False)):
        q = film_to_px(m, [(u, v) for v in np.linspace(1.6, 26.45, 9)])
        assert ((q >= 0).all() and (q[:, 0] <= w - 1).all() and (q[:, 1] <= h - 1).all()) == inside


def test_failures_do_not_raise(tmp_path):
    no_holes = analyze_image(tmp_path, np.zeros((1200, 1600), np.uint8), "黒.png")
    assert no_holes.error == "送り穴を十分に見つけられませんでした"
    assert no_holes.size == (1600, 1200) and no_holes.map is None and no_holes.box0 is None
    (tmp_path / "壊れた.jpg").write_bytes(b"not an image")
    broken = analyze(tmp_path / "壊れた.jpg")
    assert broken.error == "画像を読み込めませんでした" and broken.size is None
    r = compute_roll([no_holes, broken])
    for a in (no_holes, broken):
        d = decide(a, r, FrameSettings())
        assert d.confidence is Confidence.FAILED and d.box is None and d.reasons == (a.error,)


def test_unexpected_error_does_not_stop(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("filmscan135.imaging.pipeline.fit_lattice", lambda _: 1 / 0)
    a = analyze_image(tmp_path, np.zeros((100, 100), np.uint8))
    assert a.error == "処理できませんでした"
    assert "ZeroDivisionError" in caplog.text  # 理由はログに残る


def test_narrow_photo(tmp_path):
    """コマの一部しか写っていない写真でも止まらず、確かな結果とは言わない"""
    s = Scene(size=(1000, 1500))
    a = analyze_image(tmp_path, synth.render(s))
    assert a.error is None
    d = decide(a, compute_roll([a] * 3), FrameSettings())
    assert d.confidence is Confidence.REVIEW


def test_nearly_blank_frame(tmp_path):
    """像のないコマ。前後のコマも写っていない"""
    s = Scene(clear_bands=((-19, 19),))
    a = analyze_image(tmp_path, synth.render(s))
    d = decide(a, compute_roll([a]), FrameSettings())
    assert d.confidence is Confidence.REVIEW
    assert {d.box.left.source, d.box.right.source} <= {EdgeSource.PLACEHOLDER, EdgeSource.MEASURED}
