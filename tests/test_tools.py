"""正解の記録と重ね描きの道具(設計書11.3)"""

import csv
import json
from dataclasses import replace

import annotate
import common
import cv2
import numpy as np
import overlay
import pytest
import synth
from PIL import Image
from synth import Scene, half_scene, render

from filmscan135.imaging.lattice import film_to_px, fit_lattice, px_to_film

SOFT = dict(picture=(124.0, 3.0))
MM = {"L": (1 - 18.45, 14.0), "R": (1 + 18.45, 14.0), "T": (1.0, 1.60), "B": (1.0, 26.45)}  # 四辺の上の点


@pytest.fixture(scope="module")
def scene():
    s = Scene(angle=2, **SOFT)
    img = synth.render(s)
    return s, img, fit_lattice(img)[0]


def click_mm(a, u, v):
    a.click(*a.view.to_window(u, v))


def mark(a, key, u, v):
    """だいたいの位置(1mmほど外す)を押して拡大し、縁の上を押す"""
    assert a.edge == key and not a.zoomed
    click_mm(a, u + 0.9, v - 0.7)
    assert a.zoomed and a.edge == key
    click_mm(a, u, v)
    assert not a.zoomed


def test_recorded_points_are_photo_pixels(scene):
    s, img, m = scene
    a = annotate.Annotator(img, m)
    for k in "LRTB":
        u, v = px_to_film(m, s.truth.to_px([MM[k]]))[0]
        mark(a, k, u, v)
    assert a.edge is None
    for k, p in a.marks.items():
        assert np.abs(s.truth.to_film([p])[0] - MM[k]).max() < 0.01


def test_skip_undo_and_outside(scene):
    _, img, m = scene
    a = annotate.Annotator(img, m)
    a.click(10, annotate.HEADER - 5)  # 説明の帯
    assert not a.zoomed
    mark(a, "L", -17, 14)
    a.skip()
    assert a.marks["R"] is None and a.edge == "T"
    click_mm(a, 0, 1.6)
    a.undo()  # 拡大をやめるだけ
    assert not a.zoomed and a.edge == "T"
    a.undo()
    assert a.edge == "R" and "L" in a.marks
    a.undo()
    a.undo()  # 何も残っていなくても落ちない
    assert a.edge == "L" and not a.marks


def test_points_outside_the_photo_are_not_recorded(scene):
    _, img, m = scene
    a = annotate.Annotator(img, m)
    click_mm(a, *px_to_film(m, [(5, 900)])[0])  # 写真の左端
    assert a.zoomed
    click_mm(a, *px_to_film(m, [(-30, 900)])[0])  # 拡大した中の、写真の外
    assert a.zoomed and not a.marks


def test_image(scene):
    """検出した枠を描かない。拡大したときだけ、カーソルの位置に線を出す"""
    _, img, m = scene
    a = annotate.Annotator(img, m)
    view = a.image("a.png", (300, 300))
    assert view.shape == (a.overview.size[1] + annotate.HEADER, a.overview.size[0], 3)
    picture = view[annotate.HEADER:]
    assert (picture[..., 0] == picture[..., 1]).all() and (picture[..., 1] == picture[..., 2]).all()
    click_mm(a, -17, 14)
    line = a.image("a.png", (300, 300))
    assert (line[annotate.HEADER + 5:, 300] == annotate.CURSOR).all()
    assert not (a.image("a.png")[annotate.HEADER + 5:, 300] == annotate.CURSOR).all()


@pytest.fixture(scope="module")
def rendered():
    """縁が弓なりのコマ4枚。1枚は180度回して置き、上下辺は中央からずらしておく"""
    scenes = {f"IMG_{i}.png": Scene(size=(1920, 1300), ppm=32, angle=180 if i == 2 else i, pinch_mm=0.2,
                                    frame_v=(1.50, 26.30), **SOFT) for i in range(4)}
    return scenes, {name: synth.render(s) for name, s in scenes.items()}


@pytest.fixture
def photos(tmp_path, rendered):
    scenes, images = rendered
    folder = tmp_path / "ロール 1"
    folder.mkdir()
    for name, img in images.items():
        Image.fromarray(img).save(folder / name, compress_level=1)
    return folder, scenes


def test_annotate_main_loop(photos, monkeypatch):
    """窓の代わりに、決めた順でクリックとキーを送る"""
    folder, scenes = photos
    state = {}
    keys = iter([ord("n")] * 4 + [13] + [ord("n")] * 2 + [ord("q")])  # 1枚目は全部「読めない」、2枚目の途中で終了
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _, f: state.update(f=f))
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    assert annotate.main([str(folder)]) == 0
    truth = common.load_truth(folder / "正解.json")
    assert truth == {"IMG_0.png": {"size": [1920, 1300], "L": None, "R": None, "T": None, "B": None}}

    # 続きから始まり、左の辺をクリックで記録する
    seen = []

    def wait(_):
        seen.append(1)
        if len(seen) == 1:
            state["f"](cv2.EVENT_LBUTTONDOWN, 300, 500, 0, None)
        elif len(seen) == 2:
            state["f"](cv2.EVENT_LBUTTONDOWN, 700, 500, 0, None)
        return -1 if len(seen) < 3 else ord("n") if len(seen) < 6 else 13 if len(seen) == 6 else ord("q")

    monkeypatch.setattr(cv2, "waitKey", wait)
    assert annotate.main([str(folder)]) == 0
    truth = common.load_truth(folder / "正解.json")
    assert set(truth) == {"IMG_0.png", "IMG_1.png"}
    assert truth["IMG_1.png"]["L"] is not None and truth["IMG_1.png"]["R"] is None


def test_broken_truth_is_not_overwritten(photos, capsys):
    folder, _ = photos
    p = folder / "正解.json"
    for text in ("{壊れた", '{"frames": {"a": {"size": [10, 10], "L": [50, 5]}}}', '{"frames": {"a": {}}}'):
        p.write_text(text, "utf8")
        assert annotate.main([str(folder)]) == 1
        assert overlay.main([str(folder)]) == 1
        assert p.read_text("utf8") == text
    assert "読めません" in capsys.readouterr().out


def test_overlay(photos, capsys):
    folder, scenes = photos
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    truth = {}
    for name, s in scenes.items():
        # 正解の点は、辺の中央ではなく端の近くに置く。弓なりの辺でも、その点の所で比べる
        t, half = 0.8, 18.45 - 0.2 * (1 - 0.8**2)
        v = (1.5 + 26.3) / 2 + t * 12.4
        q = s.truth.to_px([(1 - half, v), (1 + half, v), (1 + 15, 1.50), (1 + 15, 26.30)])
        if s.angle == 180:  # 左右と上下が入れ替わる
            q = q[[1, 0, 3, 2]]
        truth[name] = {"size": [1920, 1300], **dict(zip("LRTB", q.tolist()))}
    truth["IMG_3.png"]["T"] = None
    common.save_truth(folder / "正解.json", truth)
    assert overlay.main([str(folder)]) == 0
    text = capsys.readouterr().out
    assert "0.3mm超 0" in text and "逆向きと判定: IMG_2.png" in text and "警告" not in text

    out = folder / "検出結果"
    with open(out / "検出結果.csv", encoding="utf-8-sig", newline="") as f:
        rows = {r["コマ"]: r for r in csv.DictReader(f)}
    assert rows.keys() == scenes.keys()
    for name, r in rows.items():
        assert r["確信度"] == "HIGH"
        for k in "LRTB":
            if truth[name][k] is None:
                assert r[f"{k}_差mm"] == ""
            else:
                assert abs(float(r[f"{k}_差mm"])) < 0.08, (name, k)
        with Image.open(out / f"{name}.jpg") as im:
            assert max(im.size) == overlay.LONG_SIDE
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.name in before} == before


def test_overlay_stops_without_truth(photos, tmp_path, capsys):
    """正解がないまま、誤りが0件だったように見せない。処理を始める前に止める"""
    folder, _ = photos
    for extra in ([], ["--truth", str(tmp_path / "打ち間違い.json")], ["--truth", str(folder)]):
        with pytest.raises(SystemExit) as stop:
            overlay.main([str(folder), *extra])
        assert stop.value.code == 2
        assert "正解の記録がありません" in capsys.readouterr().err
    assert not (folder / "検出結果").exists()


def test_overlay_only_draws_when_asked(photos, capsys):
    folder, _ = photos
    assert overlay.main([str(folder), "--no-truth"]) == 0
    text = capsys.readouterr().out
    assert "正解とは比べていません" in text and "HIGH 4" in text and "mm超" not in text
    assert len(list((folder / "検出結果").glob("*.jpg"))) == 4


def test_overlay_names_frames_without_truth(photos, capsys):
    folder, _ = photos
    size = {"size": [1920, 1300]}
    common.save_truth(folder / "正解.json", {"IMG_1.png": {**size, **dict.fromkeys("LRTB")},  # 四辺とも読めない
                                           "IMG_2.png": {**size, **dict.fromkeys("RTB"), "L": [100, 600]},
                                           "名前違い.png": {**size, "L": [5, 5], "R": None, "T": None, "B": None}})
    assert overlay.main([str(folder)]) == 0
    text = capsys.readouterr().out
    assert "警告: HIGHとESTIMATED: 正解と比べられないコマ 3/4" in text
    assert "IMG_0.png, IMG_1.png, IMG_3.png" in text
    assert "正解のある辺 1/16" in text


def test_overlay_warns_of_mixed_film(photos, capsys, monkeypatch):
    folder, _ = photos
    normal = overlay.compute_roll
    for change, words in ((dict(mixed=("IMG_1.png",)), "あります: IMG_1.png"), (dict(phi=None), "コマは特定できません")):
        monkeypatch.setattr(overlay, "compute_roll", lambda items: replace(normal(items), **change))
        assert overlay.main([str(folder), "--no-truth"]) == 0
        text = capsys.readouterr().out
        assert "警告: 別のフィルム" in text and words in text


def test_overlay_reports_large_errors(photos, capsys):
    folder, scenes = photos
    s = scenes["IMG_0.png"]
    truth = {"size": [1920, 1300], "L": s.truth.to_px([(1 - 18.25 + 0.5, 13.9)])[0].tolist(), "R": None, "T": None,
             "B": None}
    common.save_truth(folder / "正解.json", {"IMG_0.png": truth})
    (folder / "壊れた.jpg").write_bytes(b"x")
    assert overlay.main([str(folder)]) == 0
    text = capsys.readouterr().out
    assert "0.3mm超 1" in text and "IMG_0.png L" in text and "FAILED 1" in text


def test_overlay_checks_the_photo_size(photos, capsys):
    folder, _ = photos
    common.save_truth(folder / "正解.json", {"IMG_0.png": {"size": [100, 100], "L": [5, 5], "R": None, "T": None, "B": None}})
    assert overlay.main([str(folder)]) == 1
    assert "大きさが違います" in capsys.readouterr().out


def test_truth_file_is_readable_json(tmp_path):
    p = tmp_path / "正解.json"
    common.save_truth(p, {"写真.jpg": {"size": [10, 10], "L": [1, 2], "R": None, "T": None, "B": None}})
    assert "写真.jpg" in p.read_text("utf8") and json.loads(p.read_text("utf8"))["schema_version"] == 1
    assert not list(tmp_path.glob("*.part"))


# ---------------------------------------------------------------- 記録の見直しと、濃淡の強調


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("span", [0.12, 0.04])
def test_boost_shows_a_faint_edge(axis, span):
    """照明のむらより小さい段差でも、縁の位置を変えずに見えるようにする。送り穴が写っていても白くつぶれない"""
    ppm, step = 100, 0.02
    along, across = (np.arange(n) / ppm for n in (500, 800))
    ln = 4.5 + 0.05 * along[:, None] - step * (across > 4.0) + np.random.default_rng(0).normal(0, 0.01, (500, 800))
    ln[:80, 100:300] += 0.5  # 送り穴
    out = annotate._boosted((ln if axis == 1 else ln.T).astype(np.float32), ppm, span, (axis,))
    out = (out if axis == 1 else out.T).astype(float)
    base, picture = out[150:, 300:390].mean(), out[150:, 410:].mean()
    assert base - picture == pytest.approx(255 * step / span, rel=0.15)
    middle = (base + picture) / 2
    assert abs(int(np.argmax(out[150:].mean(0)[350:] < middle)) + 350 - 400) <= 2
    assert abs(out[180:230, 300:390].mean() - out[300:350, 300:390].mean()) < 20  # 照明のむらは残らない


def test_boost_with_the_outside_of_the_photo():
    """写真の外の黒が、近くの明るさに影響しない。写真がほとんど写っていなくても落ちない"""
    ln = np.full((60, 90), 4.0, np.float32)
    ln[:20] = ln[:, :10] = np.log(3)
    for axes in ((0,), (1,), (0, 1)):
        out = annotate._boosted(ln, 20, 0.12, axes)
        assert np.abs(out[24:, 14:].astype(int) - 204).max() <= 2 and out[:16].max() == 0
    ln[:] = np.log(3)
    ln[30, 40] = 4.0
    annotate._boosted(ln, 20, 0.12, (0, 1))


def test_changing_the_boost_keeps_the_view(scene):
    _, img, m = scene
    a = annotate.Annotator(img, m)
    first = a.image("a.png")
    a.change_boost()
    assert not np.array_equal(a.image("a.png"), first)
    click_mm(a, -17, 14)
    view = a.view
    a.change_boost()
    a.change_boost()
    assert a.view is view and a.boost == 0
    a.undo()
    assert np.array_equal(a.image("a.png"), first)


def test_redo_one_edge(scene):
    """見直しでは、1つの辺だけを選んで直せる。やめれば前の記録が残る"""
    _, img, m = scene
    a = annotate.Annotator(img, m)
    a.redo("L")  # 4辺そろうまでは効かない
    assert a.edge == "L" and not a.zoomed
    for k in "LRB":
        mark(a, k, *MM[k]) if k != "B" else a.skip()
    mark(a, "B", *MM["B"])
    before = dict(a.marks)
    assert before["T"] is None

    a.redo("R")
    assert a.zoomed and a.edge == "R"
    assert (a.image("a.png") == annotate.OLD).all(-1).any()  # 前の記録を示す
    a.undo()
    assert a.marks == before and a.edge is None and not a.zoomed
    a.redo("R")
    click_mm(a, MM["R"][0] + 0.5, MM["R"][1])
    assert a.edge is None and a.marks["R"][0] != before["R"][0]
    assert {k: v for k, v in a.marks.items() if k != "R"} == {k: v for k, v in before.items() if k != "R"}

    a.redo("T")  # 前は読めなかった辺は、全体から選ぶ
    assert not a.zoomed and a.edge == "T"
    click_mm(a, *MM["T"])
    a.undo()
    assert a.marks["T"] is None and a.edge is None


def reviewing(img, m):
    """見直しで開いたところ。4辺とも前の記録がある"""
    a = annotate.Annotator(img, m)
    a.marks = {k: tuple(np.round(film_to_px(m, [MM[k]])[0], 2).tolist()) for k in "LRTB"}
    return a, dict(a.marks)


def test_undo_keeps_the_former_record(scene):
    """見直しで、Z が前の記録を消さない"""
    _, img, m = scene
    a, before = reviewing(img, m)
    a.undo()  # まだ何も直していない
    assert a.marks == before and a.edge is None

    a.redo("L")  # 直した後で、やはり戻す
    click_mm(a, MM["L"][0] + 0.5, MM["L"][1])
    assert a.edge is None and a.marks["L"] != before["L"]
    a.undo()
    assert a.marks == before and a.edge is None
    a.skip()  # 4辺とも残っているので、「読めない」を押しても何も変わらない
    a.undo()
    assert a.marks == before


def test_undo_goes_back_one_change_at_a_time(scene):
    _, img, m = scene
    a, before = reviewing(img, m)
    a.redo("T")
    a.skip()
    once = dict(a.marks)
    assert once == {**before, "T": None}
    a.redo("T")
    click_mm(a, *MM["T"])  # 前が「読めない」なので全体から選ぶ。拡大した
    a.undo()
    assert a.marks == once and a.edge is None and not a.zoomed  # 選び直すのをやめた
    a.redo("R")
    click_mm(a, MM["R"][0] - 0.5, MM["R"][1])
    a.undo()
    assert a.marks == once
    a.undo()
    assert a.marks == before


def test_undo_after_the_first_record(scene):
    """初めて記録するコマでは、直した辺を戻した後、記録した順に消える"""
    _, img, m = scene
    a = annotate.Annotator(img, m)
    for k in "LRTB":
        mark(a, k, *MM[k])
    before = dict(a.marks)
    a.redo("L")
    a.skip()
    a.undo()
    assert a.marks == before
    a.undo()
    assert a.edge == "B" and a.marks == {k: before[k] for k in "LRT"}


@pytest.fixture
def press(monkeypatch):
    """窓の代わりに、決めた順でキーを送る"""
    for name in ("namedWindow", "imshow", "setMouseCallback"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    def send(*keys):
        it = iter([ord(k) if isinstance(k, str) else k for k in keys])
        monkeypatch.setattr(cv2, "waitKey", lambda _: next(it))

    return send


def test_review_skips_a_photo_of_another_size(photos, press, capsys):
    """記録した後で差し替わった写真。古い位置に、新しい大きさを付けて保存しない"""
    folder, _ = photos
    marks = {"L": [300.0, 600.0], "R": None, "T": None, "B": None}
    old = {f"IMG_{i}.png": {"size": size, **marks} for i, size in enumerate(([1920, 1300], [2500, 1880], [1920, 1300]))}
    common.save_truth(folder / "正解.json", old)
    press(13, "l", "n", 13)  # 1枚目はそのまま。2枚目は飛ばすので、次に直すのは3枚目
    assert annotate.main([str(folder), "--review"]) == 0
    assert "IMG_1.png: 写真の大きさが" in capsys.readouterr().out
    assert common.load_truth(folder / "正解.json") == {**old, "IMG_2.png": {**old["IMG_2.png"], "L": None}}


def test_review_keeps_the_first_record_of_every_frame(photos, press):
    """1回目の見直しの後に記録したコマも、見直す前の記録を残す"""
    folder, _ = photos
    size, marks = [1920, 1300], {"L": [300.0, 600.0], "R": None, "T": None, "B": None}
    first = {"IMG_0.png": {"size": size, **marks}}
    common.save_truth(folder / "正解.json", first)
    press("l", "n", 13)
    assert annotate.main([str(folder), "--review"]) == 0
    now = common.load_truth(folder / "正解.json")
    second = {"IMG_1.png": {"size": size, **marks}}
    common.save_truth(folder / "正解.json", {**now, **second})
    press(13, "l", "n", 13)
    assert annotate.main([str(folder), "--review"]) == 0
    assert common.load_truth(folder / "正解_見直し前.json") == {**first, **second}


def test_review_and_redo_are_exclusive(photos, capsys):
    folder, _ = photos
    for order in (["--review", "--redo", "IMG_0.png"], ["--redo", "IMG_0.png", "--review", "IMG_1.png"]):
        with pytest.raises(SystemExit) as stop:
            annotate.main([str(folder), *order])
        assert stop.value.code == 2 and "一緒に指定できません" in capsys.readouterr().err


def test_review_main_loop(photos, press, capsys):
    folder, _ = photos
    path = folder / "正解.json"
    names = [f"IMG_{i}.png" for i in range(4)]
    old = {n: {"size": [1920, 1300], "L": [300.0, 600.0], "R": None, "T": [900.0, 200.0], "B": [900.0, 1100.0]} for n in names[:3]}
    common.save_truth(path, old)

    # 1枚目はそのまま、2枚目は左を「読めない」に直し、3枚目の途中で終わる。記録のない4枚目は対象にしない
    press(13, "c", "l", "n", 13, "l", "q")
    assert annotate.main([str(folder), "--review"]) == 0
    assert "見直すのは3枚" in (said := capsys.readouterr().out) and "--from IMG_2.png" in said
    now = common.load_truth(path)
    assert now == {**old, "IMG_1.png": {**old["IMG_1.png"], "L": None}}
    backup = folder / "正解_見直し前.json"
    assert common.load_truth(backup) == old

    press("l", "n", 13)  # 続きから。最初の記録は残したまま
    assert annotate.main([str(folder), "--review", "--from", "IMG_2.png"]) == 0
    assert common.load_truth(path)["IMG_2.png"]["L"] is None and common.load_truth(backup) == old

    press(13)
    assert annotate.main([str(folder), "--review", "IMG_0.png"]) == 0
    assert annotate.main([str(folder), "--review", "ない.png"]) == 1


# ---------------------------------------------------------------- ハーフ判


def test_half_frames(tmp_path, monkeypatch, capsys):
    """1枚に2コマ。記録も重ね描きも、コマごとに分ける"""
    s = half_scene()
    cv2.imencode(".png", render(s))[1].tofile(tmp_path / "IMG_1.png")
    titles = []

    def record(a, title):
        titles.append(title)
        c = s.frame_center - 19 * (2 - len(titles))
        q = s.truth.to_px([(c - 8.7, 14.2), (c + 8.7, 14.2), (c, 2.1), (c, 26.3)])
        a.marks = {k: (round(float(x), 2), round(float(y), 2)) for k, (x, y) in zip("LRTB", q)}
        return True

    monkeypatch.setattr(annotate, "annotate", record)
    monkeypatch.setattr(annotate.cv2, "destroyAllWindows", lambda: None)
    assert annotate.main([str(tmp_path), "--half"]) == 0
    assert ["左から1つ目" in titles[0], "左から2つ目" in titles[1], len(titles)] == [True, True, 2]
    assert annotate.main([str(tmp_path), "--half"]) == 0 and len(titles) == 2  # もう残っていない
    assert overlay.main([str(tmp_path), "--half"]) == 0
    text = capsys.readouterr().out
    assert "2コマ" in text and "0.3mm超 0" in text and "警告" not in text
    assert sorted(p.name for p in (tmp_path / "検出結果").iterdir()) == ["IMG_1.png_1.jpg", "IMG_1.png_2.jpg", "検出結果.csv"]
