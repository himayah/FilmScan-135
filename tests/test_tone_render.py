"""階調と描画(設計書4.8〜4.10、11.1)。位置の分かっている合成写真を、解析から仕上がりまで通す"""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import synth
from PIL import Image
from synth import Scene

from filmscan135.core.exceptions import RenderError
from filmscan135.core.models import Confidence, DisplayStrip, FrameDecision, FrameSettings, ToneParams, ToneSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging import tone
from filmscan135.imaging.pipeline import analyze, decide
from filmscan135.imaging.render import (
    auto_turns,
    finish,
    load_linear,
    make_display_strip,
    render_export,
    render_full,
    render_preview,
    render_quad,
    shrink_strip,
    valid_quad,
)
from filmscan135.imaging.roll import compute_roll
from filmscan135.imaging.lattice import film_grid
from filmscan135.imaging.strip import V0, V1, display_grid, read_strip

AUTO = ToneSettings()
PLAIN = ToneParams(None, 0.0, 0.0, 0.0, 0.2, 1.2, 1.5)


class Shot:
    """1枚の合成写真と、その解析・帯・階調"""

    def __init__(self, folder: Path, name: str, s: Scene):
        self.scene, self.path = s, folder / f"{name}.png"
        Image.fromarray(synth.render(s)).save(self.path, compress_level=1)
        self.a = analyze(self.path)
        self.box = decide(self.a, compute_roll([self.a]), FrameSettings()).box
        self.strip = make_display_strip(self.path, self.a)
        self.tone = tone.measure_tone(self.strip, self.box)

    def full(self, perforation=False, t=AUTO):
        return render_full(load_linear(self.path)[1], self.a, self.box, self.tone, t, perforation)

    def density(self, u, v):
        u, v = np.meshgrid(u, v)
        return (tone.base_level(self.tone, u, v) - read_strip(self.strip, u, v)) / tone.LN10


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("写真")


@pytest.fixture(scope="module")
def flat(folder):
    return Shot(folder, "平ら", Scene(noise=0.5))


@pytest.fixture(scope="module")
def bent(folder):
    """傾いた照明、反り、台形、弓なり。像の中に、未露光と同じ明るさの帯がある"""
    return Shot(folder, "反り", Scene(light=0.15, tilt=(0.02, -0.015), curl_mm=0.25, bow_mm=0.3, pinch_mm=0.3,
                                    clear_bands=((-9.0, -7.0), (6.0, 7.5))))


# ---------------------------------------------------------------- 階調


def test_unexposed_density_is_zero_under_uneven_light(bent):
    assert bent.tone.surface is not None
    for u in (-7.6, 7.75):  # コマの中心は u=1.0。帯は -8〜-6 と 7〜8.5
        d = bent.density(np.arange(u - 0.4, u + 0.4, 0.05), np.arange(3, 25, 0.5))
        assert abs(np.median(d)) < 0.02
        assert np.abs(np.median(d, axis=1)).max() < 0.02  # 幅方向のどこでも


def test_tone_uses_linear_luminance(tmp_path):
    """符号化した値のままではなく、線形輝度の濃度になる"""
    rgb = np.dstack([np.full((4, 4), x, np.uint8) for x in (200, 100, 50)])
    linear = [((x / 255 + 0.055) / 1.055) ** 2.4 for x in (200, 100, 50)]
    for luma in (C.LUMA_P3, C.LUMA_SRGB):
        assert tone.linear_luminance(rgb, luma) == pytest.approx(np.dot(linear, luma), rel=1e-5)
    assert tone.linear_luminance(np.zeros((300, 2, 3), np.uint8), C.LUMA_P3) == pytest.approx(C.LUM_MIN)
    rgb = np.random.default_rng(0).integers(0, 256, (600, 50, 3), np.uint8)  # 分けて計算する行数をまたぐ
    want = np.maximum(tone.SRGB_TO_LINEAR[rgb].astype(float) @ C.LUMA_P3, C.LUM_MIN)
    assert tone.linear_luminance(rgb, C.LUMA_P3) == pytest.approx(want, rel=1e-5)


def test_nearly_blank_frame_is_not_stretched():
    noise = np.random.default_rng(0).normal(0.02, 0.01, (400, 600))
    lo, hi, gamma = tone.density_range(noise)
    assert hi - lo == pytest.approx(C.D_RANGE_MIN) and 1.0 <= gamma <= 1.6


def test_outside_of_the_photo_does_not_change_the_tone():
    """かぶりで黒が浮いたコマ。写真の外を濃度0と数えると、黒の位置が0に引かれる"""
    d = np.random.default_rng(0).uniform(0.3, 1.2, (400, 600))
    inside = np.ones_like(d, bool)
    inside[:, :90] = False
    whole = tone.density_range(d)
    d[~inside] = 8.0  # 写真の外の、意味のない値
    assert tone.density_range(d, inside) == pytest.approx(whole, abs=0.01)


def test_manual_tone():
    d = np.linspace(0, 1.4, 200)
    x = tone.apply_tone(d, PLAIN, AUTO)
    assert x.dtype == np.float32 and x.min() == 0 and x.max() == 1 and (np.diff(x) >= 0).all()
    assert tone.apply_tone(np.array([0.7]), PLAIN, AUTO)[0] == pytest.approx(0.5 ** (1 / 1.5))
    assert tone.apply_tone(np.array([0.7]), PLAIN, ToneSettings(gamma=1.0))[0] == pytest.approx(0.5)
    # 黒は幅の10%上から始まり、白は20%下で終わる
    y = tone.apply_tone(np.array([0.3, 0.31, 0.99, 1.0]), PLAIN, ToneSettings(black=0.1, white=0.2))
    assert y[0] == pytest.approx(0, abs=1e-3) and y[1] > 0 and y[2] < 1 and y[3] == pytest.approx(1)


def test_extreme_sliders_do_not_break():
    """黒と白を限度まで上げると、濃度の幅が0になる"""
    x = tone.apply_tone(np.linspace(-0.5, 3, 500), PLAIN, ToneSettings(black=0.4, white=0.6))
    assert np.isfinite(x).all() and set(np.unique(np.round(x, 3))) <= {0.0, 1.0}


# ---------------------------------------------------------------- 切り出し


def test_size_is_the_same_resolution_as_the_photo(flat):
    h, w = flat.full().shape
    assert w == pytest.approx((synth.FRAME_W - 0.2) * 40, abs=4)
    assert h == pytest.approx((synth.FRAME_B - synth.FRAME_T - 0.2) * 40, abs=4)


def test_bowed_edges_become_straight(bent):
    """弓なりを無視して切ると縁に未露光部が入り、使えば入らない"""
    def rim(box):  # 左右の端の、未露光部(像より明るいネガ=黒)の割合
        x = render_full(load_linear(bent.path)[1], bent.a, box, bent.tone, AUTO, False)
        picture = np.median(x)
        return max((x[:, :3] < picture / 4).mean(), (x[:, -3:] < picture / 4).mean())

    straight = replace(bent.box, left=replace(bent.box.left, bow=0.0),
                       right=replace(bent.box.right, bow=0.0))
    assert bent.box.left.bow == pytest.approx(0.3, abs=0.051)
    assert rim(bent.box) < 0.01
    assert rim(straight) > 0.3


def test_perforation_changes_only_the_range(flat):
    plain, wide = flat.full(), flat.full(perforation=True)
    ppm = flat.a.lattice.px_per_mm
    assert wide.shape[1] == plain.shape[1]
    assert wide.shape[0] == pytest.approx(34.47 * ppm, abs=1)
    first = int(round((flat.box.top.pos + C.INSET + C.EDGE) * ppm))
    inner = wide[first:first + plain.shape[0]]
    assert np.abs(inner - (0.9 * plain + 0.1)).mean() < 0.01  # 像の調子は変わらない(黒側の余裕の分だけ明るい)

    def at(u, v):
        x = (u - flat.box.left.pos - C.INSET) * ppm
        return wide[int((v + C.EDGE) * ppm), int(x)]

    hole = round((flat.box.center) / C.PITCH) * C.PITCH
    for v in (0, C.ROW_GAP):
        assert at(hole, v) == 0  # 送り穴
        assert at(hole + C.PITCH / 2, v) == pytest.approx(0.10, abs=0.02)  # 未露光の縁


def test_outside_of_the_photo_is_black(folder):
    s = Shot(folder, "はみ出し", Scene(offset_mm=(16.0, 0.0), noise=0.5))
    x = s.full()
    left = s.box.left.pos + C.INSET
    edge = (s.a.visible[0] - left) * s.a.lattice.px_per_mm  # ここより左は写っていない
    assert edge > 50
    assert (x[:, :int(edge) - 3] == 0).all()
    assert x[:, int(edge) + 5:].mean() > 0.2
    small = render_preview(s.strip, s.box, s.tone, AUTO, False, 700)
    assert (small[:, :int(edge * small.shape[1] / x.shape[1]) - 2] == 0).all()


@pytest.mark.parametrize("perforation", [False, True])
@pytest.mark.parametrize("name", ["flat", "bent"])
def test_preview_matches_export(request, name, perforation):
    s = request.getfixturevalue(name)
    small = render_preview(s.strip, s.box, s.tone, AUTO, perforation, 700)
    assert max(small.shape) == pytest.approx(700, abs=6)
    big = cv2.resize(s.full(perforation), small.shape[::-1], interpolation=cv2.INTER_AREA)
    assert np.abs(small - big).mean() * 255 < 3


@pytest.mark.parametrize("perforation", [False, True])
@pytest.mark.parametrize("name", ["flat", "bent"])
def test_thumbnail_from_the_small_strip(request, name, perforation):
    """縮めた帯から描いても、大きさと位置と明るさが変わらない"""
    s = request.getfixturevalue(name)
    d = shrink_strip(s.strip)
    assert d.ln_lum.nbytes * 7 < s.strip.ln_lum.nbytes and d.ppm == s.strip.ppm / C.THUMB_SHRINK
    big, small = (render_preview(x, s.box, s.tone, AUTO, perforation, 400) for x in (s.strip, d))
    assert np.abs(np.subtract(small.shape, big.shape)).max() <= 1
    big = cv2.resize(big, small.shape[::-1])
    assert np.abs(small - big).mean() * 255 < 3 and abs((small - big).mean()) * 255 < 1


def test_small_strip_at_the_border_of_the_photo():
    """写真の外と平均した画素を、とても濃い像(白)とみなさない"""
    x = np.full((21, 30), -1.0, np.float32)
    x[:, :3] = C.OUTSIDE  # 縮めた2列目は、半分が写真の外
    small = shrink_strip(DisplayStrip(0.0, x, np.empty((0, 0, 3), np.uint8))).ln_lum
    assert small.shape == (10, 15) and (small[:, :2] == C.OUTSIDE).all() and (small[:, 2:] == -1.0).all()


def test_display_grid(bent):
    """粗く計算して広げた位置が、全画素で計算したものと変わらない。帯の端まで"""
    a = bent.a
    q = film_grid(a.map, a.u0, a.u1, V0, V1, C.STRIP_PPM)
    x, y = display_grid(a.map, a.u0, a.u1)
    assert x.shape == q.shape[:2] and np.abs(x - q[..., 0]).max() < 0.3 and np.abs(y - q[..., 1]).max() < 0.3


def test_export_reads_the_photo_once_with_the_same_result(bent):
    t = ToneSettings(gamma=1.2, black=0.1, white=0.1)
    x = render_export(bent.path, bent.a, bent.box, t, True)
    assert np.array_equal(x, bent.full(True, t))


# ---------------------------------------------------------------- 四隅の指定


def _quad(s: Scene) -> np.ndarray:
    """像の四隅を、見た目の左上から時計回りに"""
    w, (t, b) = synth.FRAME_W / 2 - 0.2, s.frame_v
    c = s.frame_center
    q = s.truth.to_px([(c - w, t + 0.2), (c + w, t + 0.2), (c + w, b - 0.2), (c - w, b - 0.2)])
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def test_quad_in_both_directions(folder):
    out = []
    for angle, size in ((0, (2400, 1800)), (90, (1800, 2400))):
        s = Scene(size=size, angle=angle, noise=0.5)
        p = folder / f"四隅{angle}.png"
        Image.fromarray(synth.render(s)).save(p, compress_level=1)
        out.append(render_quad(p, _quad(s), AUTO))
    h, w = out[0].shape
    assert w / h == pytest.approx(1.5, abs=0.002)
    assert out[1].shape == pytest.approx(out[0].shape, abs=2)
    same = cv2.resize(out[1], (w, h))
    assert np.abs(same[::-1, ::-1] - out[0]).mean() < 0.02  # 回転だけで、左右は入れ替わらない
    assert np.abs(same[:, ::-1] - out[0]).mean() > 0.1
    small = render_quad(folder / "四隅0.png", _quad(Scene()), AUTO, scale=0.25)
    assert small.shape == pytest.approx((h / 4, w / 4), abs=1)
    assert np.abs(small - cv2.resize(out[0], small.shape[::-1], interpolation=cv2.INTER_AREA)).mean() < 0.005


GOOD = [(10, 10), (400, 20), (390, 300), (5, 280)]


@pytest.mark.parametrize("quad, ok", [
    (GOOD, True),
    (GOOD[1:] + GOOD[:1], True),  # どの角から始めてもよい
    (GOOD[::-1], False),  # 反時計回り。左右が入れ替わる
    ([GOOD[0], GOOD[2], GOOD[1], GOOD[3]], False),  # 辺が交差する
    ([(10, 10), (400, 20), (100, 60), (5, 280)], False),  # 内角が180度以上
    ([(10, 10)] * 4, False),
    (GOOD[:3], False),
])
def test_valid_quad(quad, ok):
    assert valid_quad(quad) is ok
    if not ok:
        with pytest.raises(RenderError):
            render_quad(Path("読まない.png"), quad, AUTO)


# ---------------------------------------------------------------- 裏返しと回転


def test_finish_mirrors_before_turning():
    x = np.array([[1, 2], [3, 4]], np.float32)
    assert finish(x, False, 0).tolist() == [[1, 2], [3, 4]]
    assert finish(x, True, 0).tolist() == [[2, 1], [4, 3]]
    assert finish(x, False, 1).tolist() == [[2, 4], [1, 3]]  # 反時計回り
    assert finish(x, True, 1).tolist() == [[1, 3], [2, 4]]
    assert finish(x, True, 2).tolist() == [[3, 4], [1, 2]]
    assert finish(x, True, 3).flags.c_contiguous


def test_auto_turns(flat):
    assert auto_turns(FrameDecision(flat.box, Confidence.HIGH, (), turned=True)) == 2
    assert auto_turns(FrameDecision(flat.box, Confidence.HIGH, ())) == 0
    assert auto_turns(FrameDecision(None, Confidence.FAILED, ("失敗",))) == 0
    assert auto_turns(None) == 0
