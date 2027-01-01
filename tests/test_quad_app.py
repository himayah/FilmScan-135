"""送り穴のないフィルムのフォルダ: セッション、設定の保存、書き出し、CLI、画面(設計書4.12、8.1、GUI設計書3.6)。写真は合成"""

import json
import shutil
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import cv2
import gui_kit
import numpy as np
import pytest
from gui_kit import pause, settle, wait
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from quad_synth import Shot

from filmscan135 import cli
from filmscan135.app import roll_session, strips
from filmscan135.app.batch import ExportStatus, Workers
from filmscan135.app.roll_session import Category, RollSession
from filmscan135.core.models import Confidence
from filmscan135.gui import pictures, strings
from filmscan135.gui.controller import Show
from filmscan135.imaging import constants as C
from filmscan135.imaging.pipeline import analyze_photo
from filmscan135.imaging.quad_roll import NO_MATCH

pytestmark = pytest.mark.usefixtures("local_data")

SHOTS = {"A.jpg": Shot(seed=1), "B.jpg": Shot(seed=2, angle=-1.5, tilt=(-2.0, 2.0)), "C.jpg": Shot(41.5, seed=3, view=1.6)}
GOOD, _, ALONE, NONE = NAMES = [*SHOTS, "D.png"]  # 6x7が2枚、6x4.5が1枚、何も写っていない写真


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("120") / "ブローニー"
    folder.mkdir()
    for n, s in SHOTS.items():
        s.write(folder / n)
    cv2.imencode(".png", np.full((900, 1200), 150, np.uint8))[1].tofile(folder / NONE)
    with ThreadPoolExecutor(4) as ex:
        return folder, dict(zip(NAMES, ex.map(lambda n: analyze_photo(folder / n, C.BROWNIE), NAMES)))


@pytest.fixture
def folder(made, tmp_path):
    return shutil.copytree(made[0], tmp_path / "ブローニー")


def finish(s, made, workers=None):
    for p in reversed(s.start_analysis()):
        for a in made[1][p.name]:
            assert s.add_analysis(s.number, replace(a, path=p))
    job = s.settle_job(workers)
    assert s.finish_analysis(job, job.run())
    return s


@pytest.fixture
def session(folder, made):
    s = RollSession(folder)
    s.set_roll(film_format="120")
    yield finish(s, made)
    s.close()


def redecide(s):
    for j in s.pending_jobs():
        assert s.finish_decision(j, j.run())


def saved(folder):
    return json.loads((folder / "filmscan135.json").read_text("utf8"))


def corners(name, shift=0.0):
    return [(float(x) + shift, float(y)) for x, y in SHOTS[name].corners()]


# ---------------------------------------------------------------- セッション


def test_categories(session):
    s = session
    assert s.names == NAMES and s.by_quad and s.can_tone_all
    # 6x4.5は1枚だけで、比べる相手がないので要確認
    assert [s.category(n) for n in NAMES] == [Category.AUTO, Category.AUTO, Category.REVIEW, Category.REVIEW]
    assert s.frame(ALONE).decision.reasons == (NO_MATCH,)
    assert s.box(NONE) is None and not s.can_step(NONE) and not s.can_edit(NONE) and not s.can_approve(NONE)
    assert s.position(GOOD) is None and s.candidates(GOOD) == [] and not s.move(GOOD, 1.0) and s.can_edit(GOOD)


def test_stepping_through_candidates(session):
    s, n = session, GOOD
    auto, others = s.analysis(n).place, s._frames[n].auto.others
    assert others and not s.step(n, -1)  # 自動の枠が先頭
    for q in others:
        assert s.step(n, 1) and s.is_pending(n)
        redecide(s)
        assert s.category(n) is Category.MANUAL and s.settings(n).quad_px == list(q)
        assert s.analysis(n).place is not auto and s.analysis(n).map is s.frame(n).decision.place.map
    assert not s.step(n, 1)
    for _ in others:
        assert s.step(n, -1)
    assert s.settings(n).quad_px is None and s.analysis(n).place is auto and s.category(n) is Category.AUTO
    assert s.step(n, 1) and s.undo() == [n] and s.analysis(n).place is auto


def test_corners(session):
    s, n = session, GOOD
    auto = np.array(s.analysis(n).place.quad_px)
    assert s.set_edge(n, "L", 1.0) and s.set_quad(n, corners(n, 8.0)) and s.settings(n).edge_offset_mm == {}
    assert s.is_pending(n) and not s.can_edit(n)
    redecide(s)
    assert np.abs(np.array(s.analysis(n).place.quad_px) - auto).max() < 3  # 近くの縁に合う
    left = s.box(n).left.pos
    assert s.set_edge(n, "L", 1.0) and s.box(n).left.pos == left + 1
    assert s.approve(n) and s.category(n) is Category.APPROVED
    assert s.step(n, -1) and s.settings(n).quad_px is None and not s.settings(n).approved  # 手で置いた四隅の前は、自動の枠
    assert s.reset(n) is False


def test_corners_where_nothing_was_found(session):
    s = session
    assert s.set_quad(NONE, [(300, 200), (900, 200), (900, 700), (300, 700)])
    redecide(s)
    assert s.box(NONE) is not None and s.category(NONE) is Category.REVIEW and s.can_approve(NONE)
    assert s.approve(NONE) and s.category(NONE) is Category.APPROVED
    assert s.set_quad(NONE, [(300, 200), (900, 700), (900, 200), (300, 700)])  # ねじれている
    redecide(s)
    assert s.box(NONE) is None and s.category(NONE) is Category.REVIEW and not s.can_approve(NONE)
    plan = s.export_plan(include_unreviewed=True)
    assert plan.no_frame == [NONE] and [j.analysis.frame_id for j in plan.jobs] == NAMES[:3]


def test_settings_survive(folder, made, session):
    s = session
    assert s.set_quad(GOOD, corners(GOOD, 4.0))
    redecide(s)
    assert s.set_edge(GOOD, "T", -0.5) and s.approve(GOOD) and s.set_exclude([ALONE], True)
    box = s.box(GOOD)
    s.save()
    data = saved(folder)
    assert data["schema_version"] == 4 and data["roll_settings"] == {"film_format": "120"}
    assert data["frames"].keys() == {f"{GOOD}|120", f"{ALONE}|120"}
    t = finish(RollSession(folder), made)
    assert t.category(GOOD) is Category.APPROVED and t.box(GOOD) == box and t.unapproved == [] and t.settings(ALONE).exclude
    t.close()


def test_settings_of_other_formats_are_apart(folder):
    """写真の名前は同じでも、枠の座標が違うので、フィルムの種類を変えたときに混ぜない"""
    s = RollSession(folder)
    s.set_exclude([GOOD], True)
    assert s.set_roll(film_format="4x5") and not s.settings(GOOD).exclude and s.names == NAMES
    s.set_exclude([ALONE], True)
    s.set_roll(film_format="120")
    assert not s.settings(ALONE).exclude
    s.set_roll(film_format="full")
    s.save()
    assert saved(folder)["schema_version"] == 2 and saved(folder)["frames"].keys() == {GOOD, f"{ALONE}|4x5"}
    assert s.settings(GOOD).exclude
    s.close()


def test_failed_decision_does_not_stop_others(folder, made, monkeypatch):
    from filmscan135.app import batch
    real = batch.quad_pipeline.decide
    monkeypatch.setattr(batch.quad_pipeline, "decide", lambda a, *r: 1 / 0 if a.frame_id == GOOD else real(a, *r))
    s = RollSession(folder)
    s.set_roll(film_format="120")
    finish(s, made)
    assert s.box(GOOD) is None and s.category(GOOD) is Category.REVIEW and s.box(ALONE) is not None
    assert not s.can_step(GOOD) and s.jobs(GOOD) == [] and not s.can_edit(GOOD)
    text = strings.explain(Category.REVIEW, s.frame(GOOD))
    assert "計算に失敗" in text and "四隅に丸" in text and "開き直す" not in text
    # 四隅を指定すれば、自動の判定がなくても直せる
    assert s.set_quad(GOOD, corners(GOOD, 4.0))
    redecide(s)
    assert s.box(GOOD) is None  # まだ失敗する
    monkeypatch.setattr(batch.quad_pipeline, "decide", real)
    (job,) = s.jobs(GOOD)  # 開き直すと、もう一度計算する
    assert s.finish_decision(job, job.run()) and s.box(GOOD) is not None and s.category(GOOD) is Category.REVIEW
    assert s.set_edge(GOOD, "L", 0.5) and s.approve(GOOD) and s.category(GOOD) is Category.APPROVED
    assert GOOD in [j.analysis.frame_id for j in s.export_plan(include_unreviewed=False).jobs]
    s.close()


def test_strips_on_disk(folder, made, monkeypatch):
    monkeypatch.setattr(strips, "IN_MEMORY", 1)
    s = RollSession(folder)
    s.set_roll(film_format="120")
    finish(s, made)
    assert all(s.analysis(n).strip is None for n in NAMES) and s.category(GOOD) is Category.AUTO
    assert s.set_quad(NONE, [(300, 200), (900, 200), (900, 700), (300, 700)])  # 枠が見つからない写真も置いてある
    redecide(s)
    assert s.box(NONE) is not None
    s.close()


def test_closing_stops_the_decision(folder, made):
    s = RollSession(folder)
    s.set_roll(film_format="120")
    for p in s.start_analysis():
        s.add_analysis(s.number, made[1][p.name][0])
    job = s.settle_job(lambda: pytest.fail("閉じた後に、子プロセスを作った"))
    s.close()
    assert {d.box for d in job.run().auto.values()} == {None}


# ---------------------------------------------------------------- 子プロセス、書き出し、CLI


def test_export(session, tmp_path):
    s = session
    s.set_roll(output_dir=tmp_path / "out", output_format="tiff")
    plan = s.export_plan(include_unreviewed=True)
    assert [j.dst.name for j in plan.jobs] == ["A_positive.tif", "B_positive.tif", "C_positive.tif"]
    results = list(gui_kit.FakeWorkers({}).export(plan.jobs, s.roll_settings, Event()))
    assert {r.status for r in results} == {ExportStatus.SAVED}
    ratio = {r.frame_id: np.divide(*Image.open(r.path).size) for r in results}
    assert ratio[GOOD] == pytest.approx(69.5 / 56, abs=0.015) and ratio[ALONE] == pytest.approx(41.5 / 56, abs=0.015)


def test_child_processes(folder, made):
    s = RollSession(folder)
    s.set_roll(film_format="120")
    with Workers(2) as w:
        found = {a.frame_id: a for a in w.analyze([folder / NONE], fmt=C.BROWNIE)}
        assert found[NONE].focal and not found[NONE].found
    finish(s, made, lambda: Workers(2))
    assert [s.category(n) for n in NAMES] == [Category.AUTO] * 2 + [Category.REVIEW] * 2
    assert s.roll[0].n == 2
    s.close()


def test_cli(folder, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main([str(folder), "--120", "--out", str(out), "--jobs", "3", "--perforation", "--include-unreviewed"]) == 1  # 枠のない写真がある
    text = capsys.readouterr().out
    assert "A.jpg  自動" in text and "書き出せなかったコマ 1コマ  D.png" in text and "ロールの基準" not in text
    assert sorted(p.name for p in out.iterdir()) == ["A_positive.jpg", "B_positive.jpg", "C_positive.jpg"]
    with pytest.raises(SystemExit):
        cli.main([str(folder), "--120", "--half"])


def test_cli_is_cancelled_while_deciding(folder, tmp_path, capsys, monkeypatch):
    """枠を決めている間の Ctrl+C でも、残りをやめて止まる"""
    real, seen = Workers.decide, []

    def decide(self, analyses, strips, known, cancel=None):
        signal.raise_signal(signal.SIGINT)
        for name, d in real(self, analyses, strips, known, cancel):
            seen.append(d)
            yield name, d

    monkeypatch.setattr(Workers, "decide", decide)
    out = tmp_path / "out"
    assert cli.main([str(folder), "--120", "--out", str(out), "--jobs", "1"]) == 1
    text = capsys.readouterr().out
    assert seen == [None] * len(NAMES) and "中止しました。書き出したファイルはありません" in text and "自動" not in text and not out.exists()


# ---------------------------------------------------------------- 画面


@pytest.fixture
def w(folder, made, monkeypatch):
    monkeypatch.setattr(pictures, "worker_count", lambda *_: 1)
    x = gui_kit.open_window(gui_kit.FakeWorkers(made[1]))
    s = RollSession(folder)
    s.set_roll(film_format="120")
    s.save()
    s.close()
    x.open_folder(folder)
    settle(x)
    yield x
    x.controller.shutdown()
    x.deleteLater()
    pause(0)


def test_window(w):
    c, f = w.controller, w.frame
    assert strings.UNPROVEN in w.notice_text.text() and w.grid.perforation.text() == strings.RIM
    w.open_frame(GOOD)
    settle(w)
    v = c.view()
    assert v.show is Show.STRIP and v.can_edit and v.spots == () and "約161 × 130 mm" not in v.info and "縦横比 1.24" in v.info
    assert f.after.text() == strings.STEP_QUADS[1][0] and f.corners.isVisible() and f.how.text() == strings.LEGEND_EDGE
    assert f.side.perforation.text() == strings.RIM
    before = c.pictures.strip(GOOD)
    f.after.click()
    settle(w)
    assert c.view().category is Category.MANUAL and c.pictures.strip(GOOD) is not before  # 帯も、新しい四角形で作り直す
    assert c.pictures.strip(GOOD).map is c.session.analysis(GOOD).map
    f.before.click()
    settle(w)
    assert c.view().category is Category.AUTO
    c.set_perforation(True)
    settle(w)
    assert type(c.view().perforation) is float


def test_dragging_an_edge(w):
    c = w.controller
    w.open_frame(GOOD)
    settle(w)
    view, b = w.frame.strip, c.session.box(GOOD)
    at = gui_kit.at(w, b.left.at(0), (b.top.pos + b.bottom.pos) / 2)
    gui_kit.drag(view.viewport(), at, at + QPoint(12, 0))
    settle(w)
    moved = c.session.settings(GOOD).edge_offset_mm
    assert moved.keys() == {"L"} and moved["L"] > 0
    middle = gui_kit.at(w, 0, C.ROW_GAP / 2)  # 枠の中をつかんでも、動かない
    gui_kit.drag(view.viewport(), middle, middle + QPoint(40, 0))
    assert c.session.settings(GOOD).edge_offset_mm == moved and c.session.settings(GOOD).quad_px is None


def test_correcting_by_corners(w):
    c, f = w.controller, w.frame
    w.open_frame(GOOD)
    settle(w)
    assert f.corners.text() == strings.CORNERS
    f.corners.click()
    wait(lambda: c.pictures.photo(GOOD) is not None)
    v = c.view()
    assert v.show is Show.PHOTO and v.can_set_quad and np.allclose(v.quad, c.session.analysis(GOOD).place.quad_px) and len(v.outline) == 60
    assert f.photo.isVisible() and f.corners.text() == strings.CORNERS_DONE
    start = f.quad.corners()[0].toPoint()
    gui_kit.drag(f.quad, start, start + QPoint(3, -3))
    settle(w)
    assert c.view().show is Show.PHOTO and c.session.settings(GOOD).quad_px is not None and c.view().category is Category.MANUAL
    assert np.abs(np.array(c.session.analysis(GOOD).place.quad_px) - SHOTS[GOOD].corners()).max() < 5
    f.corners.click()
    settle(w)
    assert c.view().show is Show.STRIP
    c.undo()
    settle(w)
    assert c.view().category is Category.AUTO
    f.corners.click()
    c.open(ALONE)  # ほかのコマへ移ると、元の画面に戻る
    assert c.view().show is Show.STRIP


def test_photo_without_a_frame(w):
    c, f = w.controller, w.frame
    w.open_frame(NONE)
    wait(lambda: c.pictures.photo(NONE) is not None)
    v = c.view()
    assert v.show is Show.PHOTO and v.label == strings.NO_BOX and "四隅に丸" in v.text and not f.corners.isEnabled()
    start = f.quad.corners()[0].toPoint()
    gui_kit.drag(f.quad, start, start + QPoint(20, 20))
    settle(w)
    v = c.view()
    assert v.show is Show.PHOTO and v.box is not None and v.can_approve and f.corners.isEnabled()  # 途中で画面が変わらない
    f.corners.click()
    settle(w)
    assert c.view().show is Show.STRIP and c.pictures.preview(NONE) is not None


def test_words_of_a_reason(w):
    frame = w.controller.session.frame(GOOD)
    d = replace(frame.auto, confidence=Confidence.REVIEW, reasons=(NO_MATCH,))
    text = strings.explain(Category.REVIEW, replace(frame, auto=d, decision=d))
    assert text.startswith(strings.REASONS[NO_MATCH][0]) and "次の候補" in text


def test_progress_while_deciding(w, monkeypatch):
    """写真を読み終えた後、枠を決める間も、止まって見えないようにする"""
    c, seen = w.controller, []
    real = c._workers.decide
    monkeypatch.setattr(c._workers, "decide", lambda *a: (seen.append((c.deciding, w._count_text())), real(*a))[1])
    c.reanalyze()
    assert not c.deciding
    settle(w)
    assert seen == [(True, strings.DECIDING)] and not c.deciding


def test_progress_after_stopping(w, monkeypatch):
    """中止した後も、読み終えた分の枠を決める間は、そう示す"""
    c, seen = w.controller, []
    workers, real, analyze, gate = c._workers, c._workers.decide, c._workers.analyze, threading.Event()

    def first_only(paths, cancel=None, *a):
        yield next(iter(analyze(paths, cancel, *a)))
        cancel.wait(10)

    monkeypatch.setattr(workers, "analyze", first_only)
    monkeypatch.setattr(workers, "decide", lambda *a: (seen.append((c.deciding, c.stopping)), gate.wait(10), real(*a))[2])
    c.reanalyze()
    wait(lambda: c.progress[0] == 1)
    assert not c.deciding and w.stop.isVisibleTo(w)
    c.stop_analysis()
    wait(lambda: seen)
    assert seen == [(True, True)] and w.count.text() == strings.DECIDING and not w.stop.isVisibleTo(w)
    gate.set()
    wait(lambda: not c.session.analyzing)
    assert len(c.session.not_analyzed) == len(NAMES) - 1 and not c.deciding and not c.stopping


def test_choosing_the_film_in_the_menu(w, made):
    c, actions = w.controller, w.film_actions
    assert actions["120"].isChecked() and w.grid.film.currentData() == "120"
    c.session.set_exclude([ALONE], True)
    quads = c._workers.analyses
    c._workers.analyses = {n: replace(a[0], format=None, focal=None, found=(), map=None, place=None, box0=None, strip=None, error="送り穴がない") for n, a in made[1].items()}
    actions["full"].trigger()
    settle(w)
    s = c.session
    assert not s.by_quad and s.names == NAMES and not s.settings(ALONE).exclude and strings.UNPROVEN not in w.notice_text.text()
    assert w.grid.perforation.text() == strings.PERFORATION
    c._workers.analyses = quads
    actions["120"].trigger()
    settle(w)
    assert s.format == C.BROWNIE and s.category(GOOD) is Category.AUTO and s.settings(ALONE).exclude
