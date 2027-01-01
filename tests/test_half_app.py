"""ハーフ判のフォルダ: セッション、設定の保存、書き出し、CLI、画面(設計書5.7、GUI設計書3.2)。写真は合成"""

import json
import shutil
from dataclasses import replace
from threading import Event

import gui_kit
import numpy as np
import pytest
from gui_kit import pause, settle, wait
from PIL import Image
from PySide6.QtWidgets import QMenu
from synth import half_scene
from test_half import write

from filmscan135 import cli
from filmscan135.app import strips
from filmscan135.app.batch import ExportStatus, Workers
from filmscan135.app.roll_session import Category, RollSession
from filmscan135.core.models import ToneSettings
from filmscan135.gui import pictures, strings
from filmscan135.imaging import constants as C
from filmscan135.imaging.pipeline import analyze_photo, move_edges

pytestmark = pytest.mark.usefixtures("local_data")

PHOTOS = ["IMG_1.png", "IMG_2.png", "IMG_3.png", "IMG_4.png"]
FRAMES = ["IMG_1.png|1", "IMG_1.png|2", "IMG_2.png|1", "IMG_2.png|2", "IMG_3.png|1", "IMG_4.png|1"]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """2コマの写真2枚、1コマだけの写真、送り穴のない写真"""
    folder = tmp_path_factory.mktemp("half") / "ハーフ"
    folder.mkdir()
    scenes = [half_scene(), half_scene(frame_center=9.4, picture=(95.0, 25.0)), half_scene(size=(960, 1300), frame_center=0.4), None]
    paths = [write(folder, s, n) for s, n in zip(scenes, PHOTOS)]
    return folder, {p.name: analyze_photo(p, C.HALF) for p in paths}


@pytest.fixture
def folder(made, tmp_path):
    return shutil.copytree(made[0], tmp_path / "ハーフ")


def analyzed(folder, made, half=True, skip=()):
    s = RollSession(folder)
    if half:
        s.set_roll(film_format="half")
    return finish(s, made, skip)


def finish(s, made, skip=()):
    paths = s.start_analysis()
    for p in reversed(paths):  # 届く順は決まっていない
        if p.name not in skip:
            for a in made[1][p.name]:
                assert s.add_analysis(s.number, a)
    job = s.settle_job()
    assert s.finish_analysis(job, job.run())
    return s


def saved(folder):
    return json.loads((folder / "filmscan135.json").read_text("utf8"))


# ---------------------------------------------------------------- セッションと保存


def test_frames_appear_as_photos_are_analyzed(folder, made):
    s = RollSession(folder)
    assert s.names == PHOTOS and s.format == C.FULL
    assert s.set_roll(film_format="half") and s.format == C.HALF
    assert s.names == [f"{p}|1" for p in PHOTOS]  # 何コマ写っているかは、解析するまで分からない
    finish(s, made)
    assert s.names == FRAMES
    assert s.category(FRAMES[0]) is Category.AUTO and s.category(FRAMES[-1]) is Category.REVIEW
    assert s.roll.n_frames == 5
    s.close()


def test_settings_of_each_frame_are_kept(folder, made):
    s = analyzed(folder, made)
    assert s.set_exclude([FRAMES[1]], True) and s.set_tone([FRAMES[3]], ToneSettings(1.4)) and s.move(FRAMES[0], -9.0)
    s.save()
    data = saved(folder)
    assert data["schema_version"] == 3 and data["roll_settings"] == {"film_format": "half"}
    assert set(data["frames"]) == {FRAMES[0], FRAMES[1], FRAMES[3]}
    s.close()
    s = RollSession(folder)
    assert s.format == C.HALF and s.names == [f"{p}|1" for p in PHOTOS]
    finish(s, made, skip=["IMG_1.png"])  # 途中でやめても、まだ見えていないコマの設定を失わない
    s.set_roll(mirror=True)
    s.save()
    assert saved(folder)["frames"].keys() == {FRAMES[0], FRAMES[1], FRAMES[3]}
    finish(s, made)
    assert s.names == FRAMES and s.settings(FRAMES[1]).exclude and s.settings(FRAMES[3]).tone.gamma == 1.4
    assert s.settings(FRAMES[0]).center_px is not None and s.replaced == []
    s.close()


def test_changing_the_format(folder, made):
    """判型を変えると解析の結果を捨てる。前の判型での設定は残し、戻せばまた使う"""
    s = RollSession(folder)
    s.set_exclude(["IMG_2.png"], True)
    number = s.number
    assert s.set_roll(film_format="half") and s.number != number and not s.ready and not s.can_undo
    finish(s, made)
    s.set_exclude([FRAMES[0]], True)
    s.save()
    assert saved(folder)["frames"].keys() == {"IMG_2.png", FRAMES[0]}
    assert s.set_roll(film_format="full") and s.names == PHOTOS and s.settings("IMG_2.png").exclude
    s.save()
    assert saved(folder)["schema_version"] == 2  # 通常サイズに戻せば、前の版のアプリでも読める
    with pytest.raises(ValueError):
        s.set_roll(film_format="medium")
    s.close()


def test_tone_to_all_waits_for_every_frame(folder, made):
    """解析が残っていると、後から足すコマに効かないので、受け付けない。中止した後も同じ"""
    s = RollSession(folder)
    assert s.can_tone_all  # 通常サイズは、はじめから全コマが分かっている
    s.set_roll(film_format="half")
    finish(s, made, skip=["IMG_2.png"])
    s.set_tone([FRAMES[0]], ToneSettings(1.8))
    assert not s.can_tone_all and not s.tone_to_all(FRAMES[0]) and s.settings(FRAMES[1]).tone.gamma is None
    finish(s, made)
    assert s.can_tone_all and s.tone_to_all(FRAMES[0]) and {s.settings(n).tone.gamma for n in FRAMES} == {1.8}
    s.close()


def test_overlapping_frames_are_reviewed(folder, made, monkeypatch):
    from filmscan135.app import roll_session
    real = roll_session.decide

    def decide(a, *rest):  # 2コマ目の枠が、1コマ目に寄った
        d = real(a, *rest)
        return replace(d, box=move_edges(d.box, {"L": -5.0, "R": -5.0})) if a.frame_id == FRAMES[1] else d

    monkeypatch.setattr(roll_session, "decide", decide)
    s = analyzed(folder, made)
    assert [s.category(n) for n in FRAMES[:3]] == [Category.REVIEW, Category.REVIEW, Category.AUTO]
    s.close()


# ---------------------------------------------------------------- 書き出し


def test_export(folder, made, tmp_path):
    s = analyzed(folder, made)
    q = [(300.0, 200.0), (700.0, 200.0), (700.0, 900.0), (300.0, 900.0)]
    assert s.set_quad(FRAMES[-1], q) and s.approve(FRAMES[-1]) and s.set_exclude([FRAMES[2]], True)
    s.set_roll(output_dir=tmp_path / "out", output_format="tiff")
    plan = s.export_plan(include_unreviewed=False)
    assert [j.dst.name for j in plan.jobs] == ["IMG_1_1_positive.tif", "IMG_1_2_positive.tif", "IMG_2_2_positive.tif",
                                               "IMG_3_1_positive.tif", "IMG_4_1_positive.tif"]
    results = list(gui_kit.FakeWorkers({}).export(plan.jobs, s.roll_settings, Event()))
    assert {r.status for r in results} == {ExportStatus.SAVED}
    for r in results:
        w, h = Image.open(r.path).size
        assert h / w == pytest.approx(4 / 3 if r.frame_id == FRAMES[-1] else 24.2 / 17.4, abs=0.03), r.frame_id  # 縦長
    s.close()


def test_child_processes_return_every_frame(folder):
    with Workers(2) as w:
        found = list(w.analyze([folder / p for p in PHOTOS], fmt=C.HALF))
        assert sorted(a.frame_id for a in found) == FRAMES
        assert sorted(a.frame_id for a in w.analyze([folder / PHOTOS[0]])) == PHOTOS[:1]


def test_cli(folder, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main([str(folder), "--half", "--out", str(out), "--jobs", "2", "--contact-sheet"]) == 1  # 送り穴のない写真がある
    text = capsys.readouterr().out
    assert "4枚" in text and "IMG_1.png の2  自動" in text and "書き出し 5コマ" in text
    assert "書き出せなかったコマ 1コマ  IMG_4.png の1" in text
    assert sorted(p.name for p in out.iterdir()) == [
        "IMG_1_1_positive.jpg", "IMG_1_2_positive.jpg", "IMG_2_1_positive.jpg", "IMG_2_2_positive.jpg",
        "IMG_3_1_positive.jpg", "ハーフ_コンタクトシート.jpg"]


def test_cli_progress_counts_photos(folder, tmp_path, capsys, monkeypatch):
    """同じ写真の2コマ目では、進み具合の行を出し直さない"""
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    (folder / PHOTOS[3]).unlink()
    (folder / PHOTOS[2]).unlink()
    cli.main([str(folder), "--half", "--out", str(tmp_path / "out"), "--jobs", "1"])
    text = capsys.readouterr().out
    assert text.count("解析しています 1 / 2") == text.count("解析しています 2 / 2") == 1


def test_strips_on_disk(folder, made, monkeypatch):
    """コマが多く、帯を一時ファイルに置くとき。| はファイル名に使えない"""
    monkeypatch.setattr(strips, "IN_MEMORY", 1)
    s = analyzed(folder, made)
    assert all(s.analysis(n).strip is None for n in FRAMES[:5]) and s.category(FRAMES[1]) is Category.AUTO
    assert np.array_equal(s._strips.load(s.analysis(FRAMES[1])).strip, made[1]["IMG_1.png"][1].strip)
    s.close()


# ---------------------------------------------------------------- 画面


@pytest.fixture
def w(folder, made, monkeypatch):
    monkeypatch.setattr(pictures, "worker_count", lambda *_: 1)
    workers = gui_kit.FakeWorkers(made[1])
    x = gui_kit.open_window(workers)
    s = RollSession(folder)
    s.set_roll(film_format="half")
    s.save()
    s.close()
    x.open_folder(folder)
    settle(x)
    yield x
    x.controller.shutdown()
    x.deleteLater()
    pause(0)


def test_window(w):
    c = w.controller
    assert c.session.names == FRAMES and [c.title(n) for n in FRAMES[:3]] == ["IMG_1_1", "IMG_1_2", "IMG_2_1"]
    assert w.grid.film.currentData() == "half" and w.grid.grid.count() == 6 and c.progress == (4, 4)
    w.open_frame(FRAMES[1])
    settle(w)
    p = c.pictures.preview(FRAMES[1])
    assert p.height() / p.width() == pytest.approx(24.2 / 17.4, abs=0.03)
    area = w.frame.result.area
    assert p.height() >= 0.9 * min(area.height(), area.width() * 24.2 / 17.4)  # 見える大きさに足りている
    u = c.session.position(FRAMES[1])
    assert c.step(1) or c.step(-1)
    settle(w)
    assert c.session.position(FRAMES[1]) != u
    c.reanalyze()  # 2コマ目は、解析が終わるまでなくなる
    assert c.current == FRAMES[0]
    settle(w)
    assert c.session.names == FRAMES and c.session.settings(FRAMES[1]).center_px is not None


def test_unfinished_analysis_counts_photos(w):
    """解析していない写真に何コマあるかは分からないので、写真の枚数で示す。明るさを全コマに当てはめるのも、そろってから"""
    c = w.controller
    w.open_frame(FRAMES[0])
    settle(w)
    assert w.frame.side.tone_all.isEnabled() and not w.frame.side.tone_all.toolTip()
    f = c.session._frames[FRAMES[2]]  # 中止して、1枚残った
    f.analysis = f.auto = f.decision = None
    c.frames_changed.emit()
    pause(0)
    assert not w.frame.side.tone_all.isEnabled() and w.frame.side.tone_all.toolTip() == strings.TONE_ALL_LATER
    assert w.count.text().endswith("未解析 1枚")
    d = w.export_dialog()
    assert "枠を決められないコマが 1コマ、まだ解析していない写真が 1枚あります" in d.missing.text()
    d.deleteLater()


def test_selection_stays_while_frames_appear(w):
    c, grid = w.controller, w.grid
    c.reanalyze()
    grid.grid.item(3).setSelected(True)
    chosen = grid.selected()
    settle(w)
    assert chosen == ["IMG_4.png|1"] and grid.selected() == chosen and grid.grid.count() == 6


def test_choosing_the_format(w, made):
    c, box = w.controller, w.grid.film
    assert [box.itemText(i) for i in range(box.count())] == list(strings.FILM.values())
    w.open_frame(FRAMES[3])
    settle(w)
    c._workers.analyses = {p: replace(a[0], frame_id=p, format=None) for p, a in made[1].items()}
    box.setCurrentIndex(box.findData("full"))
    box.activated.emit(box.currentIndex())
    assert c.session.names == PHOTOS and c.current == PHOTOS[1]
    settle(w)
    assert c.session.names == PHOTOS and c.session.ready and w.grid.grid.count() == 4


def test_choosing_the_format_in_the_menu(w, made):
    c, actions, box = w.controller, w.film_actions, w.grid.film
    menu = next(m for m in w.menuBar().findChildren(QMenu) if m.title() == "フィルム")
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == [*strings.FILM.values(), "解析し直す"]
    assert actions["half"].isChecked() and not actions["full"].isChecked()
    halves = c._workers.analyses
    c._workers.analyses = {p: replace(a[0], frame_id=p, format=None) for p, a in made[1].items()}
    actions["full"].trigger()
    settle(w)
    assert c.session.names == PHOTOS and actions["full"].isChecked() and box.currentData() == "full"
    c._workers.analyses = halves
    actions["half"].trigger()
    settle(w)
    assert c.session.names == FRAMES and actions["half"].isChecked() and box.currentData() == "half"


def test_ruined_roll_does_not_leave_a_missing_frame_open(w, monkeypatch):
    """ロール値の計算に失敗して始める前に戻すとき、2コマ目を開いていても止まらない"""
    c, errors = w.controller, []
    monkeypatch.setattr("filmscan135.gui.main_window.tell", lambda _, text: errors.append(text))
    c.reanalyze()
    wait(lambda: len(c.session.names) == 6 and c.session.ready)
    c.open(FRAMES[1])
    monkeypatch.setattr("filmscan135.app.roll_session.compute_roll", lambda _: 1 / 0)
    c.session.discard_analysis()
    c._enter()
    wait(lambda: errors)
    assert c.current == FRAMES[0] and not c.session.analyzing
