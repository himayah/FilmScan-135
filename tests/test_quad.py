"""送り穴のないフィルムの画像処理(設計書4.12)。写真は合成。実物の写真では確かめていない"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from quad_synth import FILM, SHEET, Shot

from filmscan135.core.models import Confidence, EdgeSource, ToneSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging import quad_finder, quad_strip
from filmscan135.imaging import quad_pipeline as Q
from filmscan135.imaging.lattice import film_to_px
from filmscan135.imaging.loader import focal_35mm
from filmscan135.imaging.pipeline import analyze_photo
from filmscan135.imaging.quad_finder import SHEET as SHEET_FILM
from filmscan135.imaging.quad_finder import CLOSE, CUT, STRIP, film_along, measure, shrink, to_ln
from filmscan135.imaging.quad_roll import AT_CUT, NO_MATCH, WEAK_EDGE, Group, _is_frame, groups, is_auto, off_group
from filmscan135.imaging.quad_strip import allow_fog, bands, first
from filmscan135.imaging.render import make_display_strip, outside_photo, render_export, render_preview, rough_positive
from filmscan135.imaging.strip import cut_size, rim
from filmscan135.imaging.tone import measure_tone

SHOTS = {
    "67a": Shot(seed=1),
    "67b": Shot(seed=2, angle=-1.5, tilt=(-2.0, 2.0)),
    "645a": Shot(41.5, seed=3, view=1.6),
    "645b": Shot(41.5, seed=4, view=1.6, angle=91.0),  # 縦位置
    "枠": Shot(seed=6, mask=2.0),
    "空": Shot(seed=7, blank=True),
}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("120")
    jobs = [(s.write(folder / f"{n}.jpg"), C.BROWNIE) for n, s in SHOTS.items()] + [(SHEET.write(folder / "4x5.jpg"), C.SHEET)]
    with ThreadPoolExecutor(4) as ex:
        found = {p.stem: a for (p, _), (a,) in zip(jobs, ex.map(lambda j: analyze_photo(*j), jobs))}
    return found, Q.compute_groups([found[n] for n in SHOTS])


def off_by(d, shot) -> float:
    """四隅のずれの最大。短辺を24とした値"""
    return float(np.abs(np.array(d.place.quad_px) - shot.corners()).max() / d.place.resolution)


# ---------------------------------------------------------------- 判定


@pytest.mark.parametrize("name", ["67a", "67b", "645a", "645b", "枠"])
def test_finds_the_frame(made, name):
    a, known = made[0][name], made[1]
    d = Q.decide(a, known)
    assert d.confidence is Confidence.HIGH and d.reasons == () and not d.turned
    assert off_by(d, SHOTS[name]) < 0.15
    assert {e.source for e in (d.box.left, d.box.right, d.box.top, d.box.bottom)} == {EdgeSource.MEASURED}


def test_groups_of_a_mixed_roll(made):
    wide, narrow = sorted(made[1])  # 6x7 と 6x4.5
    assert wide.ratio == pytest.approx(69.5 / 56, rel=0.01) and wide.along == pytest.approx((69.5 / 56,), rel=0.01)
    assert narrow.ratio == pytest.approx(56 / 41.5, rel=0.01)
    assert narrow.along == pytest.approx((41.5 / 56,), rel=0.01)  # 写真の縦横によらず、長手/幅


def test_sheet(made):
    a = made[0]["4x5"]
    d = Q.decide(a, (Group(120 / 95, 3),))
    assert d.confidence is Confidence.HIGH and off_by(d, SHEET) < 0.15
    assert d.place.mm * C.QUAD_SHORT == pytest.approx(95, rel=0.01)


def test_alone(made):
    """比べるコマがなければ、フィルムの幅を裏付けに使う。黒い枠でフィルムの端が見えなければ、要確認"""
    assert Q.decide(made[0]["67a"], ()).confidence is Confidence.HIGH
    d = Q.decide(made[0]["枠"], ())
    assert d.confidence is Confidence.REVIEW and NO_MATCH in d.reasons and off_by(d, SHOTS["枠"]) < 0.15


def test_nothing_to_find(tmp_path):
    p = tmp_path / "a.png"
    cv2.imencode(".png", np.full((900, 1200), 150, np.uint8))[1].tofile(p)
    (a,) = analyze_photo(p, C.BROWNIE)
    assert a.frame_id == "a.png" and a.error == Q.NO_QUAD and a.map is None and a.focal
    d = Q.decide(a, ())
    assert d.box is None and d.confidence is Confidence.FAILED and d.reasons == (Q.NO_QUAD,)
    q = [(300.0, 200.0), (900.0, 200.0), (900.0, 700.0), (300.0, 700.0)]  # 四隅を置けば、縁がなくても切り出せる
    d = Q.decide(a, (), q)
    assert np.allclose(d.place.quad_px, q, atol=0.1) and d.box.left.source is EdgeSource.MANUAL


def test_unreadable_photo(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (a,) = analyze_photo(tmp_path / "a.jpg", C.SHEET)
    assert a.error and a.size is None and a.focal is None
    assert Q.decide(a, ()).reasons == (a.error,)


# ---------------------------------------------------------------- 手で置いた四隅


def test_corners_snap_to_near_edges(made):
    a, shot = made[0]["67a"], SHOTS["67a"]
    unit = Q.decide(a, made[1]).place.resolution
    rough = shot.corners() + unit * np.array([[0.3, -0.3], [-0.2, 0.3], [0.3, 0.3], [-0.3, -0.2]])
    d = Q.decide(a, (), [tuple(q) for q in rough])
    assert off_by(d, shot) < 0.15 and d.confidence is Confidence.HIGH and d.reasons == ()
    far = shot.corners() + unit * np.array([[3, 3], [-3, 3], [-3, -3], [3, -3]])  # 像の中。近くに縁はない
    d = Q.decide(a, (), [tuple(q) for q in far])
    assert np.abs(np.array(d.place.quad_px) - far).max() < 0.05 * unit
    assert d.box.top.source is EdgeSource.MANUAL and d.box.top.bow == 0


def test_twisted_corners(made):
    c = SHOTS["67a"].corners()
    d = Q.decide(made[0]["67a"], (), [tuple(c[i]) for i in (0, 2, 1, 3)])
    assert d.box is None and d.place is None and d.confidence is Confidence.FAILED


def test_other_candidates(made):
    """選ばなかった四角形。はっきり違い、そのまま四隅として使える"""
    a = made[0]["645a"]
    d = Q.decide(a, made[1])
    assert 1 <= len(d.others) <= C.QUAD_OTHERS
    for q in d.others:
        assert np.abs(np.array(q) - d.place.quad_px).max() > 0.02 * min(a.size)
        assert Q.decide(a, made[1], q).box is not None


# ---------------------------------------------------------------- 座標と実寸


@pytest.mark.parametrize("name, mm", [("67a", 56), ("645a", 41.5), ("645b", 41.5)])
def test_placement(made, name, mm):
    a = made[0][name]
    d = Q.decide(a, made[1])
    b, p = d.box, d.place
    corners = [(b.left.pos, b.top.pos), (b.right.pos, b.top.pos), (b.right.pos, b.bottom.pos), (b.left.pos, b.bottom.pos)]
    assert np.allclose(film_to_px(p.map, corners), p.quad_px, atol=0.01)
    assert min(b.right.pos - b.left.pos, b.bottom.pos - b.top.pos) == pytest.approx(C.QUAD_SHORT)
    assert p.mm * C.QUAD_SHORT == pytest.approx(mm, rel=0.01)  # 短辺の実寸
    shown = Q.placed(a, d)
    assert shown.map is p.map and shown.resolution == p.resolution and (shown.u0, shown.u1) == p.u


@pytest.mark.parametrize("aspect, along, film, short", [
    (1.0, "", STRIP, 56), (1.24, "", STRIP, 56), (1.5, "", STRIP, 56), (2.0, "LR", STRIP, 56),
    (1.35, "", STRIP, 41.5), (1 / 1.35, "", STRIP, 41.5),  # 向きが分からなければ、6x4.5とみなす
    (1.357, "LR", STRIP, 56), (1.357, "TB", STRIP, 41.3),  # 分かれば、6x8と区別できる
    (1.263, "", SHEET_FILM, 95)])
def test_real_size(aspect, along, film, short):
    assert Q._real_size(aspect, along, film)[0] * C.QUAD_SHORT == pytest.approx(short, rel=0.02)


def test_direction_of_the_film():
    assert film_along({"TB": 0.91}, STRIP) == "LR" and film_along({"LR": 0.91}, STRIP) == "TB"
    assert film_along({}, STRIP) == film_along({"LR": 0.9, "TB": 0.9}, STRIP) == film_along({"TB": 0.94}, SHEET_FILM) == ""


def test_direction_is_compared():
    """1に近い比では、長短が入れ替わった誤りを、長辺/短辺では見つけられない"""
    def found(aspect, along):
        return SimpleNamespace(aspect=aspect, total=3.0, margin=1.0, notes=dict(edges=[0.9] * 4, along=along, fill={"TB": 0.9} if along else {}))

    (g,) = groups([[found(1.035, "LR")], [found(1.033, "LR")], [found(1 / 1.037, "TB")], [found(1.036, "")]])
    assert g.n == 4 and g.along == pytest.approx((1.035,), abs=0.002) and g.fill == 0.9
    assert off_group(found(0.956, "LR"), 0.956, g) > 0.07 > 0.012 > off_group(found(0.956, ""), 0.956, g)
    assert off_group(found(1 / 1.035, "TB"), 1 / 1.035, g) < 0.001
    assert off_group(found(0.956, "LR"), 0.956, g._replace(along=())) < 0.012


# ---------------------------------------------------------------- 見えない辺と、強い反り


@pytest.mark.parametrize("shot", [Shot(seed=8, clear=0.4), Shot(41.5, seed=9, view=1.6, clear=0.4, angle=91.0)], ids=["横", "縦"])
def test_hidden_edge_is_placed_from_the_film(made, tmp_path, shot):
    """像がなくて見えない辺は、フィルムの両端から決める。目で確かめてもらうので、自動にはしない"""
    (a,) = analyze_photo(shot.write(tmp_path / "a.jpg"), C.BROWNIE)
    d = Q.decide(a, made[1])
    assert off_by(d, shot) < 0.4
    assert d.confidence is Confidence.REVIEW and WEAK_EDGE in d.reasons


def test_strongly_curled_film(made, tmp_path):
    """辺が1.9mmふくらんでも、手で置いた四隅から、辺の中央まで合わせる"""
    shot = Shot(seed=10, bow=1.9)
    (a,) = analyze_photo(shot.write(tmp_path / "a.jpg"), C.BROWNIE)
    d = Q.decide(a, made[1], quad=[tuple(p) for p in shot.corners()])
    unit = 56 / C.QUAD_SHORT
    assert d.box.left.bow == pytest.approx(1.9 / unit, abs=0.1) and d.box.right.bow == pytest.approx(1.9 / unit, abs=0.1)
    assert {e.source for e in (d.box.left, d.box.right)} == {EdgeSource.MEASURED} and off_by(d, shot) < 0.15


def test_curl_beyond_the_snap_range(made, tmp_path):
    """弓が吸着の範囲(0.3)を超えても、縁の得点は高いまま、ほぼ直線で像に食い込む。測り直して縁に沿わせる"""
    shot = Shot(seed=21, bow=1.0)
    (a,) = analyze_photo(shot.write(tmp_path / "a.jpg"), C.BROWNIE)
    d = Q.decide(a, (), [tuple(p) for p in shot.corners()])
    bow = 1.0 / (56 / C.QUAD_SHORT)
    assert d.box.left.bow == pytest.approx(bow, abs=0.06) and d.box.right.bow == pytest.approx(bow, abs=0.06)
    assert off_by(d, shot) < 0.1


def test_film_found_elsewhere_does_not_back_a_lone_size(tmp_path):
    """黒い枠の外にわずかに見えたフィルムの両端とは、コマの半分でも幅が合う。1コマだけのサイズの裏付けにしない"""
    shot = Shot(mask=3.42, angle=89.8, tilt=(1.66, 2.06), shift=(-1.87, -0.26), view=1.4, seed=606503, clear=0.445)
    (a,) = analyze_photo(shot.write(tmp_path / "a.jpg"), C.BROWNIE)
    d = Q.decide(a, (Group(1.239, 4),))
    assert off_by(d, shot) > 5  # 素抜けとの境で切っている
    assert d.confidence is Confidence.REVIEW and NO_MATCH in d.reasons


# ---------------------------------------------------------------- 光線漏れで黒くかぶった縁


@pytest.fixture(scope="module")
def fogged(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fog")
    shots = [Shot(seed=40, fog=1.4), Shot(seed=41, fog=1.4, angle=-1.5), Shot(seed=42, fog=1.1, angle=91.0)]
    with ThreadPoolExecutor(3) as ex:
        return shots, [a for (a,) in ex.map(lambda j: analyze_photo(j[1].write(folder / f"{j[0]}.jpg"), C.BROWNIE), enumerate(shots))]


def test_fogged_rim_is_not_the_edge_of_the_frame(fogged):
    """縁が黒いと、フィルムの端の段差が、コマの縁より強く見える。端でなく、内側のコマの縁に合わせる"""
    shots, found = fogged
    known = Q.compute_groups(found)
    assert [g.n for g in known] == [3] and known[0].ratio == pytest.approx(69.5 / 56, rel=0.01)
    for a, shot in zip(found, shots):
        d = Q.decide(a, known)
        assert d.confidence is Confidence.HIGH and off_by(d, shot) < 0.15


def test_fogged_frame_alone_is_not_automatic(fogged):
    """かぶった縁では、四角形の外の明るさで確かめられない。比べるコマがなければ、要確認"""
    shots, found = fogged
    d = Q.decide(found[0], (Group(1.0, 4),))
    assert d.confidence is Confidence.REVIEW and NO_MATCH in d.reasons


def test_fog_is_found_only_on_a_fogged_film(fogged, made):
    def fog(a):
        small, k = shrink(a.strip)
        return [b.fog for b in bands(to_ln(small), a.focal * Q._scale(a) * k)]

    assert [sorted(fog(a)[0]) for a in fogged[1]] == [["B", "T"], ["B", "T"], ["L", "R"]]
    assert not any("".join(fog(made[0][n])) for n in SHOTS)  # 黒い枠(「枠」)でも、かぶりとはみなさない


@pytest.fixture(scope="module")
def rim_quads():
    """かぶったコマの縮小画像と、コマの縁に合う四角形、フィルムの両端に乗った四角形"""
    shot = Shot(seed=40, fog=1.4)
    small, k = shrink(shot.render())
    x, f, half = to_ln(small), shot.focal * k, shot.w / 2
    ends = np.array([[[-half, -FILM / 2], [half, -FILM / 2], [half, FILM / 2], [-half, FILM / 2]]])
    quads = shot.corners(), cv2.perspectiveTransform(ends, shot._matrix())[0]
    return small, f, bands(x, f), [measure(x, (q + 0.5) * k - 0.5, f, STRIP, CLOSE) for q in quads]


def test_score_on_a_fogged_rim(rim_quads):
    """コマの縁に合う辺は、外がかぶっていても減点しない。フィルムの端に乗った辺は減点し、自動にもしない"""
    small, _, strips, found = rim_quads
    good, bad = (replace(a) for a in found)
    for a in (good, bad):
        allow_fog(a, strips)
    assert sorted(good.notes["fog"]) == ["B", "T"] and not good.notes["on_end"]
    assert min(found[0].notes["rough"][k] for k in "TB") > 0.5 and good.notes["rough"]["T"] == good.notes["rough"]["B"] == 0
    assert sum(found[0].notes["beyond"]) > 1.5 and sum(good.notes["beyond"]) < 0.1
    assert good.total > found[0].total + 2
    assert sorted(bad.notes["on_end"]) == ["B", "T"] and not bad.notes["fog"]
    assert bad.total == pytest.approx(found[1].total - 2 * CUT)
    size = small.shape[::-1]
    assert AT_CUT not in is_auto(found[1], found[1], [], size) and AT_CUT in is_auto(bad, bad, [], size)


@pytest.mark.parametrize("confused", [False, True], ids=["フィルムだけ", "取り違えた帯が先"])
def test_inner_edge_is_tried_on_a_fogged_film(rim_quads, monkeypatch, confused):
    """フィルムの端に乗った四角形しか見つからなくても、内側のコマの縁に合わせ直したものを足す"""
    small, f, (band, *_), (good, bad) = rim_quads
    monkeypatch.setattr(quad_finder, "first", lambda *_: [replace(bad)])
    if confused:  # 上の端はフィルム、下の端は、その外に置いた物差しの端
        wide = np.array([[1.4, 0, 0], [0, 1.4, 0.2], [0, 0, 1]])
        wrong = band._replace(H=band.H @ wide, ends=(np.array([0, 0, -0.5]), np.array([0, 0, 0.5])), fog="T")
        monkeypatch.setattr(quad_strip, "bands", lambda *_: [wrong, band])
    found = first(small, f, STRIP)
    assert np.abs(found[0].quad - good.quad).max() < 0.15 * min(small.shape) / C.QUAD_SHORT


def test_fogged_band_is_not_the_frame(rim_quads):
    """フィルムの端に乗った四角形は、帯と同じ幅になる。かぶった帯なら本当のフィルムなので、捨てない"""
    _, _, (band, *_), (_, bad) = rim_quads
    assert band.fog and not _is_frame(band, [bad]) and _is_frame(band._replace(fog=""), [bad])


def test_ruler_beside_a_fogged_film(tmp_path):
    """フィルムの横の物差しも、縁が暗い帯に見える。写真の中央を含まないので、フィルムとはみなさない"""
    def write(job):
        i, shot = job
        g = shot.render()
        top = np.flatnonzero(g[:, 40] < 200).max() + 28
        g[top:-12], g[top:top + 7], g[-15:-12] = 120, 35, 60
        g[top + 7:top + 60, ::14] = 30  # 目盛り
        im, e = Image.fromarray(g).convert("RGB"), Image.Exif()
        e.get_ifd(0x8769)[0xA405] = 26
        im.save(tmp_path / f"{i}.jpg", quality=95, exif=e)
        return analyze_photo(tmp_path / f"{i}.jpg", C.BROWNIE)[0]

    shots = [Shot(56.0, seed=s, fog=1.4, view=2.5, shift=(0.0, -17.0), tilt=(0.5, -0.5), angle=a) for s, a in ((40, 0.6), (41, -0.8), (42, 0.3))]
    with ThreadPoolExecutor(3) as ex:
        found = list(ex.map(write, enumerate(shots)))
    known = Q.compute_groups(found)
    assert [g.n for g in known] == [3]
    for a, shot in zip(found, shots):
        d = Q.decide(a, known)
        assert d.confidence is Confidence.HIGH and off_by(d, shot) < 0.15


# ---------------------------------------------------------------- 焦点距離


def test_focal_length(tmp_path):
    im = Image.new("RGB", (40, 30))
    e = Image.Exif()
    e.get_ifd(0x8769)[0xA405] = 24
    for name, exif in (("a.jpg", e), ("a.png", e), ("b.jpg", Image.Exif())):
        im.save(tmp_path / name, exif=exif.tobytes())
    assert focal_35mm(tmp_path / "a.jpg") == focal_35mm(tmp_path / "a.png") == 24 and focal_35mm(tmp_path / "b.jpg") is None
    im.save(tmp_path / "a.tif", exif=e.tobytes())
    assert focal_35mm(tmp_path / "a.tif") == 24
    e.get_ifd(0x8769)[0xA405] = 0  # 分からないという印
    im.save(tmp_path / "c.jpg", exif=e)
    (tmp_path / "d.heic").write_bytes(b"x")
    assert focal_35mm(tmp_path / "c.jpg") is None and focal_35mm(tmp_path / "d.heic") is None


def test_focal_length_of_heif(tmp_path):
    import pillow_heif
    e = Image.Exif()
    e.get_ifd(0x8769)[0xA405] = 24
    pillow_heif.from_pillow(Image.new("RGB", (64, 64))).save(tmp_path / "a.heic", exif=e.tobytes())
    assert focal_35mm(tmp_path / "a.heic") == 24


# ---------------------------------------------------------------- 描画


def test_preview_and_export_agree(made):
    a = made[0]["645b"]
    d = Q.decide(a, made[1])
    a = Q.placed(a, d)
    s = make_display_strip(a.path, a)
    p = measure_tone(s, d.box)
    assert p.surface is not None and s.map is a.map and not s.holes
    for perforation in (False, True):
        out = render_export(a.path, a, d.box, ToneSettings(), perforation)
        r = rim(a, perforation)
        seen = render_preview(s, d.box, p, ToneSettings(), r, 400)
        width, height = cut_size(d.box, r)
        assert out.shape[1] / out.shape[0] == pytest.approx(width / height, abs=0.005)
        assert np.abs(cv2.resize(out, seen.shape[::-1], interpolation=cv2.INTER_AREA) - seen).mean() < 0.01
    # 縁まで含めると、周りに素抜け(黒)が入る。幅は約2.5mm
    assert seen[:3].mean() < 0.15 < seen[50:-50, 50:-50].mean()
    assert type(r) is float and r * a.place.mm == pytest.approx(2.5)


def test_rough_thumbnail(made):
    a = made[0]["67a"]
    x = rough_positive(a, 300)
    assert max(x.shape) == 300 and x.shape[1] / x.shape[0] == pytest.approx(69.5 / 56, abs=0.01) and 0 <= x.min() < x.max() <= 1


def test_light_outside_the_film_is_not_the_base(made):
    """切り口がコマのすぐ外にある辺。外の光を、未露光部とみなさない"""
    a = made[0]["67a"]
    d = Q.decide(a, made[1])
    s = make_display_strip(a.path, Q.placed(a, d))
    before = measure_tone(s, d.box)
    lit = s.ln_lum.copy()
    lit[:round((d.box.top.pos - 0.1 - s.v0) * 40)] += 0.5
    after = measure_tone(replace(s, ln_lum=lit), d.box)
    assert after.surface_top == pytest.approx(before.surface_top, abs=0.03) and after.hi == pytest.approx(before.hi, abs=0.05)


def test_part_outside_the_photo(made):
    a = made[0]["67a"]
    d = Q.decide(a, made[1])
    assert not outside_photo(Q.placed(a, d), d.box, False)
    d = Q.decide(a, (), [(-100.0, 100.0), (900.0, 100.0), (900.0, 800.0), (-100.0, 800.0)])
    assert outside_photo(Q.placed(a, d), d.box, False)
