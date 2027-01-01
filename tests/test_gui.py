"""画面(GUI設計書7章)。合成写真のフォルダを開き、マウスとキーで操作する"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import gui_kit
import numpy as np
import pytest
from gui_kit import HIGH1, HIGH2, HIGH3, HIGH4, NAMES, NOHOLE, SHIFT, TURNED, WEAK1, WEAK2, at, drag, hover, key, pause, settle, wait
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QFileDialog, QLabel, QMessageBox, QPushButton
from samples import once

from filmscan135.app import roll_session
from filmscan135.app.roll_session import Category
from filmscan135.app.sidecar import NAME as SIDECAR
from filmscan135.core.exceptions import SettingsSaveError
from filmscan135.gui import export_dialog, main_window, parts, pictures, strings, theme
from filmscan135.gui.frame_delegate import names_in
from filmscan135.gui.frame_list import FILTERS
from filmscan135.gui.memory import Memory
from filmscan135.imaging import constants as C
from filmscan135.imaging import pipeline, quad_roll
from filmscan135.imaging.loader import load_rgb

pytestmark = [pytest.mark.usefixtures("local_data", "raised")]
ENTER, LEFT, RIGHT, UP, DOWN = Qt.Key.Key_Return, Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down


@pytest.fixture(scope="session")
def photos(tmp_path_factory):
    """(フォルダ, 解析結果)。作るのに時間がかかるので、並行して走るほかのプロセスと共有する"""
    root = tmp_path_factory.getbasetemp()
    if "PYTEST_XDIST_WORKER" in os.environ:
        root = root.parent
    return root / "gui_photos", once(root / "gui", lambda: gui_kit.make_photos(root / "gui_photos"))


@pytest.fixture
def folder(photos, tmp_path):
    return Path(shutil.copytree(photos[0], tmp_path / "ロール1"))


@pytest.fixture
def workers(photos):
    return gui_kit.FakeWorkers(photos[1])


@pytest.fixture(autouse=True)
def answers(monkeypatch):
    """メッセージボックスの代わり。told に文言が入り、replies から答える"""

    class Answers:
        told, asked, replies = [], [], []

    a = Answers()
    a.told, a.asked, a.replies = [], [], []
    for m in (main_window, export_dialog):
        monkeypatch.setattr(m, "tell", lambda parent, text: a.told.append(text))
        monkeypatch.setattr(m, "ask", lambda parent, text, yes, no: (a.asked.append(text), a.replies.pop(0))[1])
    return a


@pytest.fixture
def opener(workers, monkeypatch):
    monkeypatch.setattr(pictures, "worker_count", lambda *_: 1)  # テストどうしで、サムネイルの計算を奪い合わない
    opened = []

    def f(folder=None, **kw):
        opened.append(gui_kit.open_window(workers, folder, **kw))
        return opened[-1]

    yield f
    for w in opened:
        w.controller.shutdown()
        w.deleteLater()
    pause(0)


@pytest.fixture
def w(opener, folder):
    return opener(folder)


@pytest.fixture
def raised(monkeypatch):
    """シグナルの先で起きた例外は、そのままではテストに伝わらない"""
    found = []
    monkeypatch.setattr(sys, "excepthook", lambda *e: found.append(e))
    yield found
    assert not found


def show(w, name):
    w.open_frame(name)
    settle(w)
    return w.controller.session


def edges(s, name):
    b = s.box(name)
    return np.array([b.left.mid, b.right.mid, b.top.mid, b.bottom.mid])


def shape(w, name):
    """見えている仕上がりの (幅, 高さ)"""
    p = w.controller.pictures.preview(name)
    return p.width(), p.height()


# ---------------------------------------------------------------- 開く、解析


def test_open_folder(opener, workers, folder):
    w = opener()
    assert w.pages.currentWidget() is w.start and not w.export_button.isEnabled() and not w.tabs[1].isEnabled()
    gate = threading.Event()
    workers.before_analysis = lambda name: name == HIGH2 and gate.wait(20)
    w.open_folder(folder)
    c = w.controller
    wait(lambda: c.progress == (3, 8))
    assert w.pages.currentWidget() is w.grid and names_in(w.grid.grid) == NAMES
    assert w.count.text() == "解析しています 3 / 8" and w.progress.isVisible() and w.stop.isVisible()
    assert not w.export_button.isEnabled() and not w.grid.turn[0].isEnabled()
    assert c.pictures.thumb(HIGH1) is not None and c.pictures.thumb(HIGH2) is None  # 仮のサムネイル
    w.open_frame(HIGH1)  # 解析中でも、終わったコマは仮の枠で見られる。枠は動かせない
    wait(lambda: c.pictures.strip(HIGH1) is not None)
    assert w.frame.badge.text().count("解析中") and not w.frame.approve.isEnabled() and not w.frame.after.isEnabled()
    gate.set()
    settle(w)
    assert {n: c.session.category(n).value for n in NAMES} == {
        HIGH1: "auto", WEAK1: "review", TURNED: "auto", HIGH2: "auto", NOHOLE: "review", WEAK2: "review", HIGH3: "auto", HIGH4: "auto"}
    assert "要確認 3" in w.count.text() and not w.progress.isVisible() and w.export_button.isEnabled()
    assert w.statusBar().currentMessage() == "解析が終わりました。要確認が 3コマあります。"
    assert w.windowTitle() == "ロール1 - filmscan135" and Memory().recent == [folder]
    wait(lambda: all(c.pictures._thumb_current(n) for n in NAMES))
    assert all(c.pictures.thumb(n) for n in NAMES)


def test_stop_and_resume(opener, workers, folder):
    w = opener()
    gate = threading.Event()
    workers.before_analysis = lambda name: name == HIGH3 and gate.wait(20)
    w.open_folder(folder)
    c = w.controller
    wait(lambda: c.progress == (6, 8))
    w.stop.click()
    assert w.count.text() == "中止しています…" and not w.stop.isEnabled()
    gate.set()
    settle(w)
    assert c.session.not_analyzed == [HIGH3, HIGH4] and "未解析 2枚" in w.count.text() and w.resume.isVisible()
    assert w.statusBar().currentMessage().startswith("解析を中止しました。残りは 2枚です。")
    show(w, HIGH4)
    assert "まだ解析していません" in w.frame.text.text() and not w.frame.side.turn[0].isEnabled()
    w.resume.click()
    settle(w)
    assert c.session.not_analyzed == [] and not w.resume.isVisible() and c.session.box(HIGH4) is not None


def test_resuming_keeps_the_notices(opener, workers, folder):
    """解析を再開しても、まだ閉じていない知らせは消えない。そのコマは解析し直さないので、二度と出なくなるため"""
    w = opener(folder)
    w.controller.rotate([HIGH1], 1)
    w.controller.save()
    w.controller.shutdown()
    with open(folder / HIGH1, "ab") as f:  # 画像は同じで、ファイルの大きさだけを変える
        f.write(b"\0" * 100)
    gate = threading.Event()
    workers.before_analysis = lambda name: name == HIGH3 and gate.wait(20)
    w = opener()
    w.open_folder(folder)
    wait(lambda: w.controller.progress == (6, 8))
    w.stop.click()
    gate.set()
    settle(w)
    assert "前回と違う写真です" in w.notice_text.text() and "IMG_1" in w.notice_text.text()
    w.resume.click()
    settle(w)
    assert w.notice.isVisible() and "IMG_1" in w.notice_text.text()
    w.reanalyze_action.trigger()
    settle(w)
    assert not w.notice.isVisible()


def test_reanalyze_keeps_settings(w):
    s = show(w, HIGH1)
    w.controller.rotate([HIGH1], 1)
    number = s.number
    w.reanalyze_action.trigger()
    settle(w)
    assert s.number != number and s.turns(HIGH1) == 1 and not s.can_undo and w.controller.current == HIGH1


def test_failure_of_the_roll_values(opener, folder, answers, monkeypatch):
    """「解析しています」のまま止まらず、やり直せる。設定は残る"""
    real, failing = roll_session.compute_roll, [True]
    monkeypatch.setattr(roll_session, "compute_roll", lambda items: 1 / 0 if failing else real(items))
    w = opener()
    w.open_folder(folder)
    w.controller.set_exclude([HIGH2], True)
    wait(lambda: answers.told)
    assert len(answers.told) == 1 and "解析を再開" in answers.told[0]
    assert not w.progress.isVisible() and not w.stop.isVisible() and w.resume.isVisible() and "未解析 8" in w.count.text()
    assert not w.export_button.isEnabled()
    failing.clear()
    w.resume.click()
    settle(w)
    s = w.controller.session
    assert s.category(HIGH1) is Category.AUTO and s.category(HIGH2) is Category.EXCLUDED and not w.resume.isVisible()


def test_strip_finished_after_the_analysis_was_discarded(w):
    """帯を計算している間に解析の結果を捨てても、止まらない。帯は使わない"""
    show(w, HIGH1)
    c, s = w.controller, w.controller.session
    strip = c.pictures.strip(HIGH1)
    assert strip is not None
    c.pictures._strips.clear()
    s.discard_analysis()
    c.pictures._take(HIGH1, pictures._Made(strip))
    assert c.pictures.strip(HIGH1) is None and HIGH1 not in c.pictures._strips


def test_failure_of_the_roll_values_without_the_folder(w, answers, monkeypatch):
    """同じときにフォルダも読めない(USBメモリを抜いた、など)。止まらずに戻る。知らせは残り、閉じたものは出し直さない"""
    def no_folder(_):
        raise FileNotFoundError(2, "指定されたパスが見つかりません。")

    show(w, HIGH1)
    c, s = w.controller, w.controller.session
    s.replaced.append(HIGH1)
    c.close_notices()
    s.unapproved.append(HIGH2)
    s.discard_analysis()
    with monkeypatch.context() as m:
        m.setattr(roll_session, "compute_roll", lambda items: 1 / 0)
        m.setattr(roll_session, "list_images", no_folder)
        c.start_analysis()
        wait(lambda: answers.told)
    assert len(answers.told) == 1 and "解析を再開" in answers.told[0]
    assert not w.progress.isVisible() and w.resume.isVisible() and c.current == HIGH1
    w.resume.click()
    settle(w)
    assert s.category(HIGH1) is Category.AUTO
    assert "確定を外しました: IMG_4" in w.notice_text.text() and "前回と違う" not in w.notice_text.text()


def test_folder_without_photos(opener, tmp_path, answers):
    w = opener()
    (tmp_path / "空").mkdir()
    w.open_folder(tmp_path / "空")
    assert w.pages.currentWidget() is w.empty and not w.tabs[0].isEnabled() and w.count.text() == ""
    w.open_folder(tmp_path / "ない")
    assert "フォルダを開けませんでした" in answers.told[0] and w.controller.session.folder.name == "空"
    assert [p.name for p in Memory().recent] == ["空"]


# ---------------------------------------------------------------- 確定


def test_enter_goes_through_reviews(w):
    s = show(w, WEAK1)
    box = w.frame.frames
    box.filter.setCurrentIndex(1)
    box.filter.activated.emit(1)
    assert names_in(box.list) == [WEAK1, NOHOLE, WEAK2] and box.filter.currentText() == "要確認(3)"
    key(box.list, ENTER)
    assert s.category(WEAK1) is Category.APPROVED and w.controller.current == NOHOLE and names_in(box.list) == [NOHOLE, WEAK2]
    key(box.list, ENTER)  # 四隅を指定するまでは、確定できない
    assert s.category(NOHOLE) is Category.REVIEW and not w.frame.approve.isEnabled()
    key(box.list, DOWN)
    pause(0)
    assert w.controller.current == WEAK2
    settle(w)
    w.frame.approve.click()
    assert w.controller.current == NOHOLE  # 後ろになければ、先頭に戻って探す
    drag(w.frame.quad, w.frame.quad.corners()[0].toPoint(), w.frame.quad.corners()[0].toPoint() + QPoint(20, 10))
    key(w.frame.quad, ENTER)
    assert s.counts()[Category.REVIEW] == 0 and "もうありません" in w.statusBar().currentMessage()
    assert "要確認なし" in w.count.text() and len(names_in(box.list)) == len(NAMES)
    assert not box.filter.model().item(1).isEnabled()  # 0件の項目は選べない


def test_cannot_approve_while_waiting(w, monkeypatch):
    s = show(w, WEAK1)
    gate, real = threading.Event(), roll_session.decide
    monkeypatch.setattr(roll_session, "decide", lambda *a: (gate.wait(20), real(*a))[1])
    before = edges(s, WEAK1)
    w.controller.move(s.position(WEAK1) + 2.0)
    assert s.is_pending(WEAK1) and not w.frame.approve.isEnabled() and "探しています" in w.frame.text.text()
    key(w.frame.frames.list, ENTER)
    w.frame.approve.click()
    assert s.category(WEAK1) is Category.REVIEW and not s.settings(WEAK1).approved and w.controller.current == WEAK1
    p = at(w, before[0], 14)
    drag(w.frame.strip.viewport(), p, p + QPoint(12, 0))  # 見えている枠は前のものなので、辺は動かせない
    assert not s.settings(WEAK1).edge_offset_mm
    gate.set()
    settle(w)
    assert w.frame.approve.isEnabled() and not s.settings(WEAK1).approved  # 押された Enter は、後から効かない


def test_estimated_and_manual_can_be_approved(w):
    s = show(w, HIGH1)
    assert not w.frame.approve.isEnabled()
    key(w.frame.frames.list, ENTER)
    assert not s.settings(HIGH1).approved and "確定しなくても" in w.statusBar().currentMessage()
    w.controller.move_edge("L", 0.5, object())
    assert s.category(HIGH1) is Category.MANUAL and w.frame.approve.isEnabled() and w.frame.side.reset.isEnabled()
    w.frame.side.reset.click()
    assert s.category(HIGH1) is Category.AUTO and not w.frame.side.reset.isEnabled()


def test_approval_can_be_withdrawn_after_reopening(opener, folder):
    """枠を動かさずに確定したコマも、開き直した後で取り消せる"""
    w = opener(folder)
    show(w, WEAK1)
    assert not w.frame.side.reset.isEnabled()
    w.frame.approve.click()
    settle(w)
    w.controller.save()
    w.controller.shutdown()
    w = opener(folder)
    s = show(w, WEAK1)
    assert s.category(WEAK1) is Category.APPROVED and not s.can_undo
    w.frame.side.reset.click()
    assert s.category(WEAK1) is Category.REVIEW and w.frame.approve.isEnabled() and not w.frame.side.reset.isEnabled()
    w.undo_action.trigger()
    assert s.category(WEAK1) is Category.APPROVED


def test_failed_decision_is_shown_as_review(w, monkeypatch):
    s = show(w, HIGH1)

    def fail(a, roll, settings):
        raise MemoryError("一時的な失敗")

    with monkeypatch.context() as m:
        m.setattr(roll_session, "decide", fail)
        w.controller.move(s.position(HIGH1) + 0.8)
        settle(w)
        assert strings.NO_BOX in w.frame.badge.text() and "処理できませんでした" in w.frame.text.text()
        assert "要確認 4" in w.count.text() and not w.frame.approve.isEnabled()
        show(w, HIGH4)
    show(w, HIGH1)  # 開き直すと、もう一度計算する
    assert s.category(HIGH1) is Category.MANUAL and "要確認 3" in w.count.text()


def test_failed_candidates_are_not_tried_again_and_again(w, monkeypatch):
    s, tried, real = show(w, HIGH1), [], roll_session.decide

    def fail(a, roll, settings):
        tried.append((a.frame_id, settings.center_px))
        if len(tried) > 50:  # 繰り返しているときに、いつまでも終わらないのを防ぐ
            return real(a, roll, settings)
        raise MemoryError("一時的な失敗")

    with monkeypatch.context() as m:
        m.setattr(roll_session, "decide", fail)
        show(w, HIGH4)
        w.controller.set_tone(None, gamma=1.5)  # 関係のない操作でも、頼み直さない
        settle(w)
        assert len(tried) == len(set(tried)) == len(s.jobs(HIGH4)) > 2
    show(w, HIGH1)
    show(w, HIGH4)  # 開き直すと、もう一度計算する
    assert not s.jobs(HIGH4)


def test_old_decisions_do_not_pile_up(w, monkeypatch):
    """コマを続けて送っても、通り過ぎたコマの計算を待たずに、今のコマを計算する"""
    s = show(w, NOHOLE)
    gate, real, started = threading.Event(), roll_session.decide, []

    def decide(a, *rest):
        started.append(a.frame_id)
        gate.wait(20)
        return real(a, *rest)

    monkeypatch.setattr(roll_session, "decide", decide)
    for name in (HIGH1, WEAK1, HIGH2, WEAK2, HIGH3):
        w.controller.open(name)
    w.controller.move(s.position(HIGH3) + 0.8)  # 動かした位置は、候補より先
    here = s.settings(HIGH3).center_px
    w.controller.open(HIGH4)
    assert s.is_pending(HIGH3) and s.settings(HIGH3).center_px == here
    gate.set()
    settle(w)
    assert started[:2] == [HIGH1] * 2 and started[2] == HIGH3 and set(started[3:]) == {HIGH4}
    assert not s.jobs(HIGH4) and not s.is_pending(HIGH3) and s.jobs(WEAK1)


def test_waiting_frame_on_the_screen_comes_first(w, monkeypatch):
    """再判定を待つコマがいくつかあれば、開いているコマから計算する"""
    s = show(w, NOHOLE)
    gate, real, started = threading.Semaphore(0), roll_session.decide, []

    def decide(a, *rest):
        started.append(a.frame_id)
        gate.acquire(timeout=20)
        return real(a, *rest)

    monkeypatch.setattr(roll_session, "decide", decide)
    w.controller.open(HIGH1)
    for name in (HIGH2, HIGH3):  # フォルダでの順番は、HIGH2 が先
        w.controller.open(name)
        w.controller.move(s.position(name) + 0.8)
    wait(lambda: len(started) == 2)
    gate.release()  # 1つだけ終わらせると、次の1つが始まる
    wait(lambda: len(started) == 3)
    assert started == [HIGH1, HIGH1, HIGH3] and s.is_pending(HIGH2)
    gate.release(100)
    settle(w)
    assert not s.is_pending(HIGH2) and not s.is_pending(HIGH3)


class Held:
    """コマ name の center の再判定を、最初の1回だけ、開けるまで止めておく"""

    def __init__(self, monkeypatch, name, center, fail=False):
        self.open, self.rolls = threading.Event(), []  # rolls は、頼まれたときのロール値
        real = roll_session.decide

        def decide(a, roll, settings):
            if (a.frame_id, settings.center_px) == (name, center):
                self.rolls.append(roll)
                if len(self.rolls) == 1:
                    self.open.wait(20)
                    if fail:
                        raise MemoryError("一時的な失敗")
            return real(a, roll, settings)

        monkeypatch.setattr(roll_session, "decide", decide)


def test_decision_with_the_old_roll_is_asked_again(opener, workers, folder, monkeypatch):
    """中止した解析を再開した後で、前のロール値の再判定が返る。捨てて、同じ位置を新しいロール値で計算し直す"""
    gate = threading.Event()
    workers.before_analysis = lambda name: name == HIGH3 and gate.wait(20)
    w = opener()
    w.open_folder(folder)
    c = w.controller
    wait(lambda: c.progress == (6, 8))
    w.stop.click()
    gate.set()
    settle(w)
    s = c.session
    held = Held(monkeypatch, HIGH1, s.jobs(HIGH1)[0].center)
    c.open(HIGH1)
    wait(lambda: held.rolls and len(s.jobs(HIGH1)) == 1)  # ほかの候補は終わった
    w.resume.click()
    wait(lambda: s.ready and not s.not_analyzed and len(s.jobs(HIGH1)) == 1)
    assert held.rolls[0] is not s.roll and len(held.rolls) == 1
    held.open.set()
    wait(lambda: not s.jobs(HIGH1))
    assert len(held.rolls) == 2 and held.rolls[1] is s.roll


def test_failure_in_the_closed_folder_is_forgotten(opener, folder, monkeypatch):
    """フォルダを開き直した後で、前の計算の失敗が返る。同じコマの同じ位置でも、今のフォルダの失敗とみなさない"""
    w = opener(folder)
    c = w.controller
    last = c.session.jobs(HIGH1)[-1].center
    held = Held(monkeypatch, HIGH1, last, fail=True)
    c.open(HIGH1)
    wait(lambda: held.rolls and len(c.session.jobs(HIGH1)) == 1)
    w.open_folder(folder)
    settle(w)
    s = c.session
    first = Held(monkeypatch, HIGH1, s.jobs(HIGH1)[0].center)  # 前の失敗が返るまで、最後の候補の順番が来ないようにする
    c.open(HIGH1)
    wait(lambda: first.rolls)
    held.open.set()
    pause(300)
    first.open.set()
    wait(lambda: not s.jobs(HIGH1))


# ---------------------------------------------------------------- 帯の上の操作


@pytest.mark.parametrize("name, mirror", [(HIGH1, False), (HIGH1, True), (TURNED, False), (TURNED, True)])
def test_drag_frame_follows_the_mouse(w, name, mirror):
    """裏返しや180度のときも、見た目の左右どおりに動く"""
    s = show(w, name)
    w.controller.set_mirror(mirror)
    before, view = edges(s, name), w.frame.strip.viewport()
    c = s.position(name)
    start = at(w, c, 14)
    ppm = abs(w.frame.strip.transform().m11())
    drag(view, start, start + QPoint(round(4.75 * ppm), 0))  # 画面の右へ、送り穴1つ分
    settle(w)
    moved = edges(s, name)
    seen = [w.frame.strip.mapFromScene(x[0], 14).x() for x in (before, moved)]
    assert seen[1] - seen[0] == pytest.approx(4.75 * ppm, abs=0.6 * ppm)
    assert min(abs(u - s.position(name)) for u in s.candidates(name)) < 0.01  # 候補に吸着する
    w.undo_action.trigger()  # 1回のドラッグは1手
    assert edges(s, name) == pytest.approx(before) and not s.can_undo
    key(w.frame.frames.list, RIGHT)  # 逆向きのコマがあるロールでは、候補は送り穴1つ分より細かく並ぶ
    settle(w)
    assert ppm < w.frame.strip.mapFromScene(edges(s, name)[0], 14).x() - seen[0] <= seen[1] - seen[0] + 1


def test_click_outside(w):
    s = show(w, HIGH1)
    view, right = w.frame.strip.viewport(), edges(s, HIGH1)[1]
    p = at(w, right + 2.0, 14)
    hover(view, p)
    target = w.frame.strip._hover  # 押す前に、移動先を示す
    assert target.box.left.mid < right + 2.0 < target.box.right.mid and edges(s, HIGH1)[1] == right
    QTest.mouseClick(view, gui_kit.LEFT, gui_kit.NONE, p)
    settle(w)
    b = s.box(HIGH1)
    assert b.left.mid < right + 2.0 < b.right.mid and s.position(HIGH1) == pytest.approx(target.u, abs=0.01)
    hover(view, at(w, s.position(HIGH1), 14))
    assert w.frame.strip._hover is None


def test_shift_drag_is_free(w):
    s = show(w, WEAK1)
    view, u = w.frame.strip.viewport(), s.position(WEAK1)
    ppm = abs(w.frame.strip.transform().m11())
    start = at(w, u, 14)
    end = start + QPoint(round(1.4 * ppm), 0)
    drag(view, start, end, SHIFT, release=False)
    assert s.position(WEAK1) == u and w.frame.strip._ghost == pytest.approx(u + 1.4, abs=0.05)  # 離すまでは、行き先を見せるだけ
    QTest.mouseRelease(view, gui_kit.LEFT, SHIFT, end)
    settle(w)
    assert s.position(WEAK1) == pytest.approx(u + 1.4, abs=0.05) and min(abs(x - s.position(WEAK1)) for x in s.candidates(WEAK1)) > 1
    assert s.box(WEAK1).center == pytest.approx(u + 1.4, abs=C.PHASE_TOL)
    assert s.category(WEAK1) is Category.REVIEW  # 動かしただけでは、要確認のまま


def test_shift_drag_finds_edges(w):
    """0.45mm以内に縁があれば、そこに合う"""
    s = show(w, HIGH1)
    before, u = edges(s, HIGH1), s.position(HIGH1)
    ppm = abs(w.frame.strip.transform().m11())
    start = at(w, u, 14)
    drag(w.frame.strip.viewport(), start, start + QPoint(round(0.35 * ppm), 0), SHIFT)
    settle(w)
    assert s.position(HIGH1) == pytest.approx(u + 0.35, abs=0.08) and edges(s, HIGH1) == pytest.approx(before, abs=0.05)


def test_drag_edges(w):
    s = show(w, HIGH1)
    view, before = w.frame.strip.viewport(), edges(s, HIGH1)
    ppm = abs(w.frame.strip.transform().m11())
    p = at(w, before[1], 14)
    drag(view, p + QPoint(3, 0), p + QPoint(3 + round(ppm), 0))  # つかんだ所のずれは、移動に含めない
    right = round(ppm) / ppm
    assert edges(s, HIGH1) - before == pytest.approx([0, right, 0, 0], abs=0.02)
    q = at(w, 1.0, before[2])
    drag(view, q, q + QPoint(0, -round(0.5 * ppm)))
    assert edges(s, HIGH1) - before == pytest.approx([0, right, -round(0.5 * ppm) / ppm, 0], abs=0.02)
    p = at(w, before[1] + right, 14)
    drag(view, p, p + QPoint(round(9 * ppm), 0))  # 検出した位置から3mmまで
    assert edges(s, HIGH1)[1] - before[1] == pytest.approx(3.0)
    for _ in range(3):
        w.undo_action.trigger()
    assert edges(s, HIGH1) == pytest.approx(before) and not s.can_undo


def test_no_position_beyond_the_end(w):
    s = show(w, HIGH1)
    for _ in range(12):
        key(w.frame.frames.list, RIGHT)
    settle(w)
    assert s.position(HIGH1) == pytest.approx(s.candidates(HIGH1)[-1], abs=0.01)
    assert w.statusBar().currentMessage() == "この先に、動かせる位置はありません。"


# ---------------------------------------------------------------- 向きと、フォルダ全体の設定


def test_turned_frame_and_same_direction(w):
    s = w.controller.session
    assert [s.turns(n) for n in NAMES] == [0, 0, 2, 0, 0, 0, 0, 0]
    show(w, HIGH1)
    w.frame.side.turn[0].click()
    w.frame.side.rest.click()
    assert [s.turns(n) for n in NAMES] == [1, 1, 3, 1, 1, 1, 1, 1] and "7コマ" in w.statusBar().currentMessage()
    w.undo_action.trigger()
    w.undo_action.trigger()
    assert [s.turns(n) for n in NAMES] == [0, 0, 2, 0, 0, 0, 0, 0]


def test_rotate_selection_in_grid(w):
    s, grid = w.controller.session, w.grid.grid
    w.grid.turn[2].click()
    assert "選んでください" in w.statusBar().currentMessage() and not s.can_undo
    for i, held in ((0, gui_kit.NONE), (2, SHIFT)):
        QTest.mouseClick(grid.viewport(), gui_kit.LEFT, held, grid.visualItemRect(grid.item(i)).center())
    assert w.grid.selected() == NAMES[:3] and "3コマを選択中" in w.grid._selected.text()
    shortcuts = {x.key().toString(): x for x in w.findChildren(QShortcut)}
    shortcuts["F"].activated.emit()
    assert [s.turns(n) for n in NAMES] == [2, 2, 0, 0, 0, 0, 0, 0] and w.grid.selected() == NAMES[:3]
    shortcuts["R"].activated.emit()
    assert s.turns(HIGH1) == 1
    shortcuts["Shift+R"].activated.emit()
    assert s.turns(HIGH1) == 2
    key(grid, ENTER)
    assert w.pages.currentWidget() is w.frame and w.controller.current == TURNED


def test_rotation_does_not_draw_again(w, monkeypatch):
    show(w, HIGH1)
    wait(lambda: all(w.controller.pictures._thumb_current(n) for n in NAMES))
    wait(lambda: not w.controller.pictures._back_busy)
    monkeypatch.setattr(pictures, "render_preview", None)
    wide = shape(w, HIGH1)
    image = w.controller.pictures.preview(HIGH1).toImage()
    w.controller.set_mirror(True)
    assert w.controller.pictures.preview(HIGH1).toImage() == image.flipped(Qt.Orientation.Horizontal)
    w.controller.rotate([HIGH1], 1)
    assert shape(w, HIGH1) == wide[::-1]


def test_roll_settings(opener, workers, folder, tmp_path):
    other = Path(shutil.copytree(folder, tmp_path / "ロール2"))
    w = opener(folder)
    show(w, HIGH1)
    plain = shape(w, HIGH1)
    w.show_page(0)
    w.grid.perforation.click()
    assert w.frame.side.perforation.isChecked() is False  # 見えていない画面は、開いたときに直す
    w.show_page(1)
    settle(w)
    assert w.frame.side.perforation.isChecked() and shape(w, HIGH1)[1] > plain[1] * 1.3
    wait(lambda: all(w.controller.pictures._thumb_current(n) for n in NAMES))
    for n in (HIGH1, TURNED, HIGH4):
        t = w.controller.pictures.thumb(n)
        assert t.height() / t.width() == pytest.approx((C.ROW_GAP + 2 * C.EDGE) / 36.7, abs=0.02)
    w.frame.side.mirror.click()
    w.open_folder(other)
    settle(w)
    assert not w.grid.perforation.isChecked() and not w.grid.mirror.isChecked()
    w.open_folder(folder)  # 切り替えるときに保存されている
    settle(w)
    assert w.grid.perforation.isChecked() and w.grid.mirror.isChecked()
    show(w, HIGH1)
    w.frame.side.perforation.click()
    settle(w)
    assert shape(w, HIGH1) == plain


# ---------------------------------------------------------------- 明るさ、キー


def test_tone_slider(w):
    s = show(w, HIGH1)
    slider, image = w.frame.side.sliders["gamma"], w.controller.pictures.preview(HIGH1).toImage()
    assert "自動" in w.frame.side._values["gamma"].text()
    handle, y = 7 + round((slider.value() - 60) / 180 * (slider.width() - 14)), slider.height() // 2
    drag(slider, QPoint(handle, y), QPoint(slider.width() - 40, y))
    settle(w)
    gamma = s.settings(HIGH1).tone.gamma
    assert gamma > 1.9 and w.frame.side._values["gamma"].text() == f"{gamma:.2f}"
    assert w.controller.pictures.preview(HIGH1).toImage() != image
    assert w.focusWidget() is w.frame.frames.list  # 離したら、一覧に戻る
    w.undo_action.trigger()  # 1回のドラッグは1手
    settle(w)
    assert s.settings(HIGH1).tone.gamma is None and not s.can_undo
    assert w.controller.pictures.preview(HIGH1).toImage() == image
    QTest.mouseClick(slider, gui_kit.LEFT, gui_kit.NONE, QPoint(slider.width() - 5, y))  # つまみ以外を押しても同じ
    assert s.settings(HIGH1).tone.gamma is not None and w.focusWidget() is w.frame.frames.list
    w.undo_action.trigger()
    w.controller.set_tone(None, black=0.1)
    w.frame.side.tone_all.click()
    assert all(s.settings(n).tone.black == 0.1 for n in NAMES)
    w.frame.side.tone_auto.click()
    assert s.settings(HIGH1).tone.black == 0 and s.settings(HIGH2).tone.black == 0.1


def test_keys_on_slider_do_not_move_frame(w):
    s = show(w, HIGH1)
    slider, before = w.frame.side.sliders["black"], edges(s, HIGH1)
    slider.setFocus()
    key(slider, RIGHT)
    key(slider, RIGHT)
    assert slider.value() == 2 and s.settings(HIGH1).tone.black == 0.02 and edges(s, HIGH1) == pytest.approx(before)
    key(slider, ENTER)
    assert not s.settings(HIGH1).approved


def test_keys_on_slider_are_one_step_per_frame_and_slider(w):
    """続けて押したキーは1手。ただし、別のコマや別のスライダーの操作とはまとめない"""
    sliders = w.frame.side.sliders

    def press(name, tone, times=1):
        s = show(w, name)
        sliders[tone].setFocus()
        for _ in range(times):
            key(sliders[tone], RIGHT)
        return s

    def values():
        return [(t.black, t.white) for t in (s.settings(n).tone for n in (HIGH1, HIGH4))]

    s = press(HIGH1, "black", 3)
    press(HIGH4, "black")
    press(HIGH4, "white", 2)
    show(w, HIGH1)
    press(HIGH4, "white")  # ほかのコマを見てから戻ったら、別の手
    seen = [values()]
    while s.can_undo:
        w.undo_action.trigger()
        settle(w)
        seen.append(values())
    assert seen == [[(0.03, 0), (0.01, 0.03)], [(0.03, 0), (0.01, 0.02)], [(0.03, 0), (0.01, 0)], [(0.03, 0), (0, 0)], [(0, 0), (0, 0)]]


def test_undo_moves_to_the_frame(w):
    s = show(w, HIGH1)
    w.frame.side.exclude.click()
    assert s.category(HIGH1) is Category.EXCLUDED and w.frame.text.text() == "このコマは書き出しません。"
    show(w, HIGH4)
    w.undo_action.trigger()
    assert w.controller.current == HIGH1 and not s.settings(HIGH1).exclude
    w.redo_action.trigger()
    assert s.settings(HIGH1).exclude


def test_filter_keeps_the_open_frame(w):
    show(w, HIGH1)
    box = w.frame.frames
    box.filter.activated.emit(FILTERS.index(Category.AUTO))
    assert names_in(box.list) == [HIGH1, TURNED, HIGH2, HIGH3, HIGH4]
    w.controller.move_edge("L", 0.3, object())
    assert names_in(box.list)[0] == HIGH1  # 絞り込みに合わなくなっても、ほかへ移るまで残す
    key(box.list, DOWN)
    pause(0)
    assert w.controller.current == TURNED and names_in(box.list) == [TURNED, HIGH2, HIGH3, HIGH4]
    w.open_frame(WEAK1)
    assert box.filter.currentIndex() == 0


# ---------------------------------------------------------------- 送り穴が見つからない、読めない


def test_quad(w):
    s = show(w, NOHOLE)
    wait(lambda: w.controller.pictures.photo(NOHOLE) is not None)
    page = w.frame
    assert page.quad.isVisible() and not page.strip.isVisible() and not page.before.isVisible()
    assert page.side.sliders["gamma"].value() == 100 and page.side._values["gamma"].text() == "自動 "
    assert strings.NO_BOX in page.badge.text() and "四隅に丸を合わせて" in page.text.text() and not page.approve.isEnabled()
    p = [q.toPoint() for q in page.quad.corners()]
    drag(page.quad, p[0], p[0] + QPoint(30, 20))
    assert page.approve.isEnabled() and s.settings(NOHOLE).quad_px[0] != s.settings(NOHOLE).quad_px[3]
    drag(page.quad, p[1], p[3] + QPoint(-30, 5))
    assert not page.approve.isEnabled() and "ねじれている" in page.text.text()
    w.undo_action.trigger()
    page.approve.click()
    assert s.category(NOHOLE) is Category.APPROVED
    wait(lambda: w.controller.pictures._thumb_current(NOHOLE))
    show(w, HIGH1)
    assert page.strip.isVisible() and not page.quad.isVisible() and page.before.isVisible()


def test_unreadable_photo(opener, workers, folder):
    (folder / HIGH2).write_bytes(b"broken")
    workers.analyses = workers.analyses | {HIGH2: pipeline.analyze(folder / HIGH2)}
    w = opener(folder)
    show(w, HIGH2)
    assert "ファイルが壊れていないか" in w.frame.text.text() and not w.frame.approve.isEnabled()
    assert w.controller.pictures.thumb(HIGH2) is None and w.controller.pictures.preview(HIGH2) is None


@pytest.mark.parametrize("missing", [WEAK1, WEAK2], ids=["次のコマ", "次の要確認"])
def test_missing_photo_is_not_read_again_and_again(w, folder, monkeypatch, missing):
    """先読みに失敗したコマは、状態が変わるか開き直すまで読まない。裏のスレッドが1本でも、サムネイルが後に続く"""
    p, tried, real = w.controller.pictures, [], pictures.make_display_strip
    wait(lambda: all(p._thumb_current(n) for n in NAMES))
    if missing == WEAK2:
        w.controller.set_exclude([WEAK1, NOHOLE], True)
    hidden = (folder / missing).rename(folder / "よけておく.bin")
    monkeypatch.setattr(pictures, "make_display_strip", lambda path, a: (tried.append(path.name), real(path, a))[1])
    show(w, HIGH1)
    wait(lambda: not p._back_busy and not p._front_busy)
    pause(200)
    assert tried.count(missing) == 1
    w.controller.set_tone(None, gamma=2.0)
    w.frame.side.tone_all.click()
    wait(lambda: all(p._thumb_current(n) for n in NAMES))
    pause(200)
    assert tried.count(missing) <= 3 and p.thumb(HIGH4) is not None  # 仕上がりとサムネイルで1回ずつ
    hidden.rename(folder / missing)
    show(w, missing)
    assert p.strip(missing) is not None and not p.is_broken(missing)


def test_pictures_of_closed_frames_are_dropped(w, monkeypatch):
    """画面用に変えた仕上がりも、上限を超えたら捨てる"""
    monkeypatch.setattr(pictures, "STRIPS", 4)
    p = w.controller.pictures
    for n in NAMES:
        show(w, n)
    wait(lambda: not p._back_busy)
    kept = {n for kind, n in p._pixmaps if kind == "preview"}
    assert len(p._previews) == 4 and HIGH4 in kept and kept <= set(p._previews)


# ---------------------------------------------------------------- 古い結果


class Gate:
    """画像の計算を、開けるまで止めておく"""

    def __init__(self, monkeypatch):
        self.open, self.waiting = threading.Event(), 0
        real = pictures.render_preview

        def f(*a):
            self.waiting += 1
            self.open.wait(20)
            return real(*a)

        monkeypatch.setattr(pictures, "render_preview", f)


def test_old_pictures_do_not_remain(w, monkeypatch):
    show(w, HIGH1)
    p = w.controller.pictures
    gate = Gate(monkeypatch)
    w.controller.set_tone(None, gamma=2.0)
    wait(lambda: gate.waiting)
    w.controller.set_perforation(True)  # 計算している間に、切り出す範囲を変える
    w.controller.set_tone(None, gamma=0.7)
    gate.open.set()
    settle(w)
    wait(lambda: all(p._thumb_current(n) for n in NAMES))
    last = p.preview(HIGH1).toImage()
    assert last.height() / last.width() > 0.9
    p._previews.clear()  # 今の状態から描き直したものと同じ
    p.refresh()
    settle(w)
    assert p.preview(HIGH1).toImage() == last


def test_thumbnails_are_redrawn_without_the_photos(w, monkeypatch):
    """範囲の切り替えと、明るさを全コマに当てはめたときは、残しておいた縮めた帯から描き直す"""
    p, c = w.controller.pictures, w.controller
    show(w, HIGH1)
    wait(lambda: all(p._thumb_current(n) for n in NAMES))
    p._strips.clear()  # 先読みで残っている帯に頼らない
    c.current = None
    p._current = None
    read = []
    monkeypatch.setattr(pictures, "make_display_strip", lambda path, a: read.append(path.name))
    before = {n: p._thumbs[n].img for n in (HIGH2, HIGH3, HIGH4)}
    c.set_perforation(True)
    wait(lambda: all(p._thumb_current(n) for n in NAMES))
    wide = {n: p._thumbs[n].img for n in before}
    assert all(wide[n].shape[0] > before[n].shape[0] * 1.2 for n in before)
    c.current = HIGH1
    c.set_tone(None, gamma=0.5)
    c.tone_to_all()
    c.current = None
    wait(lambda: all(p._thumb_current(n) for n in NAMES))
    assert all(p._thumbs[n].img.mean() < wide[n].mean() - 5 for n in before)
    assert not read


def test_small_strips_are_limited(opener, folder, monkeypatch):
    monkeypatch.setattr(pictures, "SMALLS", 2)
    w = opener(folder)
    p = w.controller.pictures
    for on in (False, True):
        w.controller.set_perforation(on)
        wait(lambda: all(p._thumb_current(n) for n in NAMES))
        assert len(p._smalls) == 2 and not any(p.is_broken(n) for n in NAMES)


def test_closing_during_the_last_decisions(opener, folder, monkeypatch):
    """解析の最後の判定の途中で終了したら、残りのコマは計算しない"""
    gate, real, tried = threading.Event(), roll_session.decide, []
    monkeypatch.setattr(roll_session, "decide", lambda a, *rest: (tried.append(a.frame_id), gate.wait(20), real(a, *rest))[2])
    w = opener()
    w.open_folder(folder)
    wait(lambda: tried)
    threading.Timer(0.3, gate.set).start()  # 終了の処理が、動いている計算を待ち始めた後
    w.controller.shutdown()
    assert len(tried) == 1


def test_results_of_another_folder_are_dropped(opener, folder, tmp_path, monkeypatch):
    other = tmp_path / "ロール2"
    other.mkdir()
    for a, b in ((HIGH1, HIGH4), (HIGH4, HIGH1), (HIGH2, HIGH2), (HIGH3, HIGH3)):  # 同じ名前で、中身の違う写真
        shutil.copy(folder / b, other / a)
    w = opener(folder)
    c = w.controller
    gate = Gate(monkeypatch)
    w.open_frame(HIGH1)
    wait(lambda: gate.waiting)
    c._workers.analyses = {n: pipeline.analyze(other / n) for n in (HIGH1, HIGH2, HIGH3, HIGH4)}
    w.open_folder(other)
    assert c.current is None and c.pictures.thumb(HIGH1) is None and w.pages.currentWidget() is w.grid
    gate.open.set()
    settle(w)
    show(w, HIGH1)
    seen = c.pictures.strip(HIGH1).rgb
    row = seen[seen.shape[0] // 2, ::40, 0].astype(int)
    assert np.ptp(row[len(row) // 3:len(row) // 2]) < 60 and c.session.names == [HIGH1, HIGH2, HIGH3, HIGH4]
    assert c.session.analysis(HIGH1).path.parent == other and load_rgb(other / HIGH1).shape == (1300, 1920, 3)


# ---------------------------------------------------------------- 設定の保存


def test_settings_are_saved(opener, folder):
    w = opener(folder)
    show(w, HIGH1)
    w.controller._save_timer.setInterval(30)
    w.controller.rotate([HIGH1], 1)
    wait((folder / SIDECAR).exists)
    assert json.loads((folder / SIDECAR).read_text("utf8"))["frames"][HIGH1]["quarter_turns"] == 1
    w.controller.set_mirror(True)
    w.close()
    assert not w.isVisible() and json.loads((folder / SIDECAR).read_text("utf8"))["roll_settings"]["mirror"] is True
    assert Memory().geometry is not None


@pytest.mark.parametrize("text, words, closable", [("{壊れている", "元のファイルは", True),
                                                   ('{"schema_version": 99, "app": "filmscan135"}', "変更は保存されません", False)])
def test_unreadable_settings_are_kept(opener, folder, text, words, closable):
    (folder / SIDECAR).write_text(text, "utf8")
    w = opener(folder)
    show(w, HIGH1)
    assert w.notice.isVisible() and words in w.notice_text.text() and w.notice_close.isVisible() == closable
    w.controller.rotate([HIGH1], 1)
    assert w.controller.save() is None
    assert text in [p.read_text("utf8") for p in folder.glob(f"{SIDECAR}*")]
    w.notice_close.click()
    assert w.notice.isVisible() != closable


def test_close_when_settings_cannot_be_saved(opener, folder, answers, monkeypatch):
    w = opener(folder)
    w.controller.rotate([HIGH1], 1)

    def fail():
        raise SettingsSaveError("書けない")

    monkeypatch.setattr(w.controller.session, "save", fail)
    w.controller._autosave()
    assert "設定を保存できませんでした" in w.statusBar().currentMessage()
    answers.replies = [False, True]
    w.close()
    assert w.isVisible() and "失われます" in answers.asked[0]
    w.close()
    assert not w.isVisible()


# ---------------------------------------------------------------- 書き出し


def dialog(w):
    d = w.export_dialog()
    d.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    d.show()
    return d


def test_export(w, folder):
    s = show(w, HIGH2)
    w.controller.move_edge("L", 0.3, object())
    d = dialog(w)
    assert d.title.text() == "5コマを書き出します" and "2コマ" in d.warning.text() and d.include.currentIndex() == 0
    assert "手動調整 1コマ" in d.contains.text() and "枠を決められないコマが 1コマ" in d.missing.text()
    d.include.setCurrentIndex(1)
    assert d.title.text() == "7コマを書き出します"
    d.include.setCurrentIndex(0)
    key(d, ENTER)  # 「書き出す」と同じ
    assert w.controller.exporting
    wait(lambda: not w.controller.exporting)
    assert d.result_title.text() == "5コマを書き出しました" and not d.retry.isVisible() and d.open_folder.isEnabled()
    assert d.result_text.text() == os.sep.join(("保存先: …", "ロール1", "positive")) and d.result_text.toolTip() == str(folder / "positive")
    names = [f"{Path(n).stem}_positive.jpg" for n in (HIGH1, TURNED, HIGH2, HIGH3, HIGH4)]
    assert sorted(p.name for p in (folder / "positive").iterdir()) == names
    key(d, ENTER)
    assert not d.isVisible()
    d = dialog(w)
    d.review.click()  # 要確認のコマを見る
    assert not d.isVisible() and w.controller.filter is Category.REVIEW and s.category(w.controller.current) is Category.REVIEW


def test_exported_file_matches_the_screen(w, folder):
    """切り出す範囲、向き、明るさが、見えていた仕上がりと同じ"""
    c = w.controller
    show(w, TURNED)
    c.set_perforation(True)
    c.set_mirror(True)
    c.rotate([TURNED], 1)
    c.move_edge("L", 0.4, object())
    c.set_tone(None, gamma=1.3, black=0.1)
    settle(w)
    seen = c.pictures.preview(TURNED).toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    seen = np.frombuffer(seen.constBits(), np.uint8).reshape(seen.height(), seen.bytesPerLine())[:, :seen.width()].astype(float)
    d = dialog(w)
    d.go.click()
    wait(lambda: not c.exporting)
    d.close_button.click()
    saved = load_rgb(folder / "positive" / "IMG_3_positive.jpg")[..., 0]
    assert saved.shape[0] / saved.shape[1] == pytest.approx(seen.shape[0] / seen.shape[1], abs=0.01) and saved.shape[0] > saved.shape[1]
    small = cv2.resize(saved, seen.shape[::-1], interpolation=cv2.INTER_AREA)
    assert np.abs(small - seen).mean() < 3
    assert np.abs(small[:, ::-1] - seen).mean() > 6 and np.abs(small[::-1] - seen).mean() > 6  # 向きが違えば、はっきり違う


def test_export_waits_for_decisions(w, monkeypatch):
    s = show(w, HIGH1)
    gate, real = threading.Event(), roll_session.decide
    monkeypatch.setattr(roll_session, "decide", lambda *a: (gate.wait(20), real(*a))[1])
    w.controller.move(s.position(HIGH1) + 2.0)
    d = dialog(w)
    assert not d.go.isEnabled() and "待っています" in d.title.text()
    gate.set()
    settle(w)
    assert d.go.isEnabled() and "コマを書き出します" in d.title.text()
    d.reject()


def test_stop_export(w, workers, folder, answers):
    d, gate = dialog(w), threading.Event()
    workers.before_export = lambda name: name == TURNED and gate.wait(20)
    d.go.click()
    wait(lambda: d._count == 1)
    assert d.progress_text.text() == "書き出しています 1 / 5"
    answers.replies = [False, True]
    d.reject()
    assert d.isVisible() and w.controller.exporting and d.stop.isEnabled()
    d.reject()
    gate.set()
    wait(lambda: not w.controller.exporting)
    assert d.isVisible() and "中止したので、書き出していないコマ: 4コマ" in d.result_text.text()
    assert [p.name for p in (folder / "positive").iterdir()] == ["IMG_1_positive.jpg"]
    d.reject()
    assert not d.isVisible()


def test_retry_failed_export(w, folder):
    photo = folder / HIGH3
    hidden = photo.rename(folder / "よけておく.bin")
    d = dialog(w)
    d.go.click()
    wait(lambda: not w.controller.exporting)
    assert "書き出せなかったコマ: 1コマ" in d.result_text.text() and "画像を読み込めませんでした: IMG_7" in d.result_text.text()
    hidden.rename(photo)
    d.retry.click()
    wait(lambda: not w.controller.exporting)
    assert d.result_title.text() == "5コマを書き出しました" and not d.retry.isVisible()
    d.close_button.click()


def test_nothing_was_written(w, folder):
    """1コマも書き出さなかったとき。保存先があれば、開いて確かめられる"""
    w.controller.set_output(contact_sheet=True)
    out = folder / "positive"
    out.write_text("同じ名前のファイルがあり、フォルダを作れない")
    d = dialog(w)
    d.go.click()
    wait(lambda: not w.controller.exporting)
    assert d.result_title.text() == "書き出したコマはありません" and not d.open_folder.isEnabled() and d.retry.isVisible()
    assert "書き出し先に保存できませんでした: IMG_1、IMG_3、IMG_4、IMG_7、IMG_8" in d.result_text.text()
    assert "コンタクトシートは作っていません" in d.result_text.text() and "保存先" not in d.result_text.text().splitlines()[0]
    out.unlink()
    d.retry.click()
    wait(lambda: not w.controller.exporting)
    assert d.result_title.text() == "5コマを書き出しました" and len(list(out.iterdir())) == 6
    d.close_button.click()
    w.controller.set_output(contact_sheet=False, on_conflict="skip")
    d = dialog(w)
    d.go.click()
    wait(lambda: not w.controller.exporting)
    assert d.result_title.text() == "書き出したコマはありません" and d.open_folder.isEnabled() and not d.retry.isVisible()
    assert "書き出さなかったコマ: 5コマ" in d.result_text.text()
    d.close_button.click()


def test_contact_sheet(w, workers, folder):
    s, d = w.controller.session, dialog(w)
    assert not d.contact_sheet.isChecked() and not s.roll_settings.contact_sheet
    d.contact_sheet.click()
    assert s.roll_settings.contact_sheet
    made, photo = folder / "positive" / "ロール1_コンタクトシート.jpg", folder / HIGH3
    hidden = photo.rename(folder / "よけておく.bin")
    texts, show_progress = [], d._show_progress
    d._show_progress = lambda: (show_progress(), texts.append(d.progress_text.text()))
    d.go.click()
    wait(lambda: not w.controller.exporting)
    assert texts[-2:] == ["書き出しています 4 / 5", "コンタクトシートを作っています…"]
    assert f"コンタクトシート: {made.name}" in d.result_text.text() and d.retry.isVisible()
    four = load_rgb(made).shape
    hidden.rename(photo)
    d.retry.click()
    wait(lambda: not w.controller.exporting)
    assert d.result_title.text() == "5コマを書き出しました" and not d.retry.isVisible()
    assert load_rgb(made).shape[1] > four[1] and len(list(made.parent.iterdir())) == 6  # 前のものを置き換える
    d.close_button.click()
    assert dialog(w).contact_sheet.isChecked()


def test_contact_sheet_cannot_be_made(w, folder):
    """コマの結果は残り、コンタクトシートだけをやり直せる"""
    w.controller.set_output(contact_sheet=True, on_conflict="overwrite")
    made = folder / "positive" / "ロール1_コンタクトシート.jpg"
    made.mkdir(parents=True)
    d = dialog(w)
    d.go.click()
    wait(lambda: not w.controller.exporting)
    assert d.result_title.text() == "5コマを書き出しました" and d.retry.isVisible()
    assert "コンタクトシートを作れませんでした: 書き出し先に保存できませんでした" in d.result_text.text()
    made.rmdir()
    d.retry.click()
    wait(lambda: not w.controller.exporting)
    assert d.result_title.text() == "5コマを書き出しました" and made.is_file() and not d.retry.isVisible()
    d.close_button.click()


def test_no_contact_sheet_after_stopping(w, workers, folder, answers):
    w.controller.set_output(contact_sheet=True)
    d, gate = dialog(w), threading.Event()
    workers.before_export = lambda name: name == TURNED and gate.wait(20)
    d.go.click()
    wait(lambda: d._count == 1)
    d.stop.click()
    gate.set()
    wait(lambda: not w.controller.exporting)
    assert "コンタクトシートは作っていません" in d.result_text.text()
    assert [p.name for p in (folder / "positive").iterdir()] == ["IMG_1_positive.jpg"]
    d.close_button.click()


def test_output_settings(w, folder, tmp_path, answers):
    s, d = w.controller.session, dialog(w)
    d.set_folder(folder)
    assert "写真のフォルダそのもの" in answers.told[0] and s.roll_settings.output_dir is None
    d.set_folder(tmp_path / "別")
    d.format.setCurrentIndex(1)
    d.format.activated.emit(1)
    d.conflict.setCurrentIndex(2)
    d.conflict.activated.emit(2)
    r = s.roll_settings
    assert (r.output_dir, r.output_format, r.on_conflict) == (tmp_path / "別", "tiff", "skip") and d.where.text().endswith("別")
    d.reject()


# ---------------------------------------------------------------- 表示、起動


@pytest.mark.parametrize("size", [(1200, 720), (1440, 900), (2560, 1080)])
def test_texts_fit(opener, folder, size):
    w = opener(folder, size=size)

    def cut(root):
        found = []
        for x in root.findChildren(QLabel) + root.findChildren(QPushButton) + root.findChildren(QCheckBox):
            if x.isVisible():
                need = x.heightForWidth(x.width()) if isinstance(x, QLabel) and x.wordWrap() else 0
                if x.width() < x.sizeHint().width() and not need or need > x.height():
                    found.append(x.text())
        return found

    assert w.size().toTuple() == size and not cut(w)
    for name in (WEAK1, NOHOLE, HIGH1):
        show(w, name)
        pause(30)
        assert not cut(w)
    s = w.controller.session
    s.roll_settings.include_perforation or w.controller.set_perforation(True)
    pause(30)
    assert not cut(w) and w.frame.images.orientation() == (Qt.Orientation.Horizontal if size[0] > 2000 else Qt.Orientation.Vertical)
    d = dialog(w)
    pause(30)
    assert not cut(d)
    d.reject()


@pytest.mark.parametrize("reason", [pipeline.WEAK_BUT_CLEAR, pipeline.LEFT_INFERRED])
def test_thin_is_said_once(reason):
    """「とても薄いコマ」を、理由の文と前置きの両方で言わない"""
    frame = SimpleNamespace(decision=SimpleNamespace(box=True), auto=SimpleNamespace(reasons=(reason,)))
    assert strings.explain(Category.ESTIMATED, frame, thin=True).count("とても薄いコマ") == 1


@pytest.mark.parametrize("reasons", [
    (pipeline.NEIGHBOR_CONFLICT,), (pipeline.SMALL_MARGIN, pipeline.NEIGHBOR_CONFLICT), (pipeline.DISAGREE, pipeline.END_HIDDEN)])
def test_no_dragging_where_it_does_not_help(reasons):
    """ドラッグすると信じなかった位置に飛ぶ、または同じ推定に戻るコマでは、辺を動かすよう勧める"""
    frame = SimpleNamespace(decision=SimpleNamespace(box=True), auto=SimpleNamespace(reasons=reasons))
    text = strings.explain(Category.REVIEW, frame)
    assert "辺を動かして" in text and "ドラッグ" not in text


def test_every_reason_has_words():
    names = ("WEAK_EDGE", "CLOSE_SECOND", "NO_MATCH", "LINE_GOES_ON", "TWO_FRAMES", "BAD_WIDTH", "FILM_OUTLINE", "AT_CUT", "UNEVEN",
             "BENT_EDGE", "OFF_CENTER", "SKEWED")  # 送り穴のないフィルム。同じファイルに、判型の名前などの文字列もある
    reasons = {v for k, v in vars(pipeline).items() if k.isupper() and isinstance(v, str)} | {getattr(quad_roll, n) for n in names}
    assert reasons == set(strings.REASONS)


def test_missing_library_is_reported(local_data):
    code = ("import sys; sys.modules['PySide6'] = None\n"
            "import filmscan135.__main__ as m\n"
            "m._tell = print\n"
            "sys.exit(m.main())")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, env=os.environ | {"PYTHONIOENCODING": "utf-8"}, timeout=60)
    assert done.returncode == 1 and "必要なライブラリを読み込めませんでした" in done.stdout.decode("utf-8")
    assert "ライブラリを読み込めない" in (local_data / "logs" / "filmscan135.log").read_text("utf-8")


def test_other_errors_at_the_start_are_reported(local_data):
    """ライブラリはあっても、読み込みの途中で失敗することがある。何も出さずに終わらない"""
    code = ("import sys\n"
            "import filmscan135.__main__ as m\n"
            "class Broken:\n"
            "    def find_spec(self, name, *_):\n"
            "        if name == 'filmscan135.app.strips': raise OSError('DLLを読めない')\n"
            "sys.meta_path.insert(0, Broken())\n"
            "m._tell = print\n"
            "sys.exit(m.main())")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, env=os.environ | {"PYTHONIOENCODING": "utf-8"}, timeout=60)
    assert done.returncode == 1 and done.stdout.decode("utf-8").strip() == "OSError: DLLを読めない"
    assert "起動に失敗" in (local_data / "logs" / "filmscan135.log").read_text("utf-8")


# ---------------------------------------------------------------- Windows と Mac で、同じ手順にする


def test_choosing_a_photo_opens_its_folder(opener, folder, monkeypatch):
    """フォルダを選ぶ画面は、Windows では中の写真が見えないので、写真を1枚選んでもらう"""
    w, seen = opener(), []

    def choose(d, result):
        seen.append(d)
        assert d.fileMode() == QFileDialog.FileMode.ExistingFile
        assert d.labelText(QFileDialog.DialogLabel.Accept) == "このフォルダを開く"
        for name in ("*.heic", "*.jpg", "*.jpeg", "*.tif", "*.png"):
            assert name in d.nameFilters()[0]
        return result

    monkeypatch.setattr(QFileDialog, "selectedFiles", lambda d: [str(folder / HIGH2)])
    monkeypatch.setattr(QFileDialog, "exec", lambda d: choose(d, 0))
    w.open_button.click()
    assert len(seen) == 1 and w.controller.session is None  # やめたとき
    monkeypatch.setattr(QFileDialog, "exec", lambda d: choose(d, 1))
    w.open_button.click()
    settle(w)
    assert len(seen) == 2 and w.controller.session.folder == folder and names_in(w.grid.grid) == NAMES


def test_questions_look_the_same(monkeypatch):
    """OS の警告の画面を使わず、実行するボタンを右に置く。Enter と Esc は、やめる方"""
    gui_kit.app()
    seen = []

    def look(box):
        box.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        box.show()
        pause(0)
        assert box.testOption(QMessageBox.Option.DontUseNativeDialog)
        buttons = sorted(box.buttons(), key=lambda b: b.mapTo(box, QPoint(0, 0)).x())
        chosen = [b and b.text() for b in (box.defaultButton(), box.escapeButton())]  # 閉じると、ボタンも消える
        seen.append(([b.text() for b in buttons], chosen))
        box.hide()

    monkeypatch.setattr(QMessageBox, "exec", look)
    assert not parts.ask(None, "中止しますか?", "中止する", "続ける")
    assert seen.pop() == (["続ける", "中止する"], ["続ける", "続ける"])
    parts.tell(None, "開けませんでした。")
    assert len(seen.pop()[0]) == 1


def test_tab_reaches_every_control():
    """Mac の初期設定では、ボタンやスライダーに移らない"""
    gui_kit.app()
    assert QApplication.styleHints().tabFocusBehavior() == Qt.TabFocusBehavior.TabFocusAllControls


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac だけの見た目")
def test_focus_is_visible_on_buttons_without_a_border(w):
    """「全コマ」のタブと「書き出す…」にも、Tab で移ったときに青い枠が出る。大きさは変わらない"""
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, False)  # offscreen でも、有効なウィンドウでないとフォーカスが付かない
    w.hide()
    w.show()
    w.activateWindow()
    wait(w.isActiveWindow)
    color = QColor(theme.FOCUS)
    for b in (*w.tabs, w.export_button):
        assert b.isEnabled()
        shown = []
        for focused in (False, True):
            (b if focused else w.grid.grid).setFocus(Qt.FocusReason.TabFocusReason)
            pause(0)
            assert b.hasFocus() == focused
            img = b.grab().toImage()
            shown.append((img.pixelColor(img.width() // 2, 0) == color, b.sizeHint()))
        assert [x[0] for x in shown] == [False, True] and shown[0][1] == shown[1][1], b.text()


def test_python_versions_agree():
    """起動.bat、起動.command、pyproject.toml が求める Python の版"""
    root = Path(__file__).parents[1]
    for name in ("起動.bat", "起動.command"):
        assert "not (3, 12) <= sys.version_info[:2] <= (3, 14)" in (root / name).read_text("utf-8")
    assert 'requires-python = ">=3.12"' in (root / "pyproject.toml").read_text("utf-8")


# ---------------------------------------------------------------- 起動.bat、起動.command

MAC = sys.platform == "darwin"
LAUNCHER = "起動.command" if MAC else "起動.bat"


@pytest.fixture(scope="module")
def launcher(tmp_path_factory):
    """起動.bat か 起動.command と、最小の .venv、動いたことを記録するだけの filmscan135。できた後で、フォルダの名前を変えてある"""
    root = tmp_path_factory.mktemp("launcher") / "before"  # .pth は環境の文字コードで読まれるので、英字だけにする
    (root / "src" / "filmscan135").mkdir(parents=True)
    (root / "src" / "filmscan135" / "__main__.py").write_text(
        "import pathlib, sys\n"
        "pathlib.Path('started.part').write_text(repr((__file__, sys.argv[1:])), 'utf-8')\n"
        "pathlib.Path('started.part').rename('started.txt')\n", "utf-8")
    here = Path(__file__).parents[1]
    for name in (LAUNCHER, "requirements.lock"):
        shutil.copy(here / name, root / name)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / ".venv")], check=True, timeout=120)
    packages = next((root / ".venv").glob("lib/python*/site-packages" if MAC else "Lib/site-packages"))
    (packages / "__editable__.filmscan135.pth").write_text(str(root / "src"), "utf-8")
    shutil.copy(root / "requirements.lock", root / ".venv" / "requirements.lock")
    return root.rename(root.with_name("今の 場所"))


def launch(root, *args):
    (root / "started.txt").unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PATH", "PYTHONPATH")}
    # Python が見つからないので、準備に進んだら止まる
    env["PATH"] = "/usr/bin:/bin" if MAC else str(Path(os.environ["SYSTEMROOT"]) / "System32")
    done = subprocess.run([str(root / LAUNCHER), *args], capture_output=True, stdin=subprocess.DEVNULL, env=env,
                          creationflags=0 if MAC else subprocess.CREATE_NO_WINDOW, timeout=60)
    return done.returncode, done.stdout.decode("utf-8", "replace")


def test_launcher_works_after_the_folder_is_moved(launcher):
    """準備のときに記録された src の場所は、フォルダを移すと無くなる"""
    code, out = launch(launcher, "a b")
    assert code == 0 and "準備" not in out
    started, end = launcher / "started.txt", time.monotonic() + 20
    while not started.exists() and time.monotonic() < end:  # gui_kit.wait は、QApplication がないと戻らない
        time.sleep(0.05)
    assert started.read_text("utf-8") == repr((str(launcher / "src" / "filmscan135" / "__main__.py"), ["a b"]))


@pytest.mark.parametrize("ready", [None, "PySide6==6.0.0\n"], ids=["準備が途中", "更新の前の版"])
def test_launcher_prepares_when_libraries_differ(launcher, ready):
    lock = launcher / ".venv" / "requirements.lock"
    lock.unlink(missing_ok=True) if ready is None else lock.write_text(ready, "utf-8")
    try:
        code, out = launch(launcher)
    finally:
        shutil.copy(launcher / "requirements.lock", lock)
    # Mac では、できている .venv の Python を使って先へ進み、pip がないので止まる
    reason = "準備に失敗しました" if MAC else "Python(3.12、3.13、3.14)が見つかりませんでした"
    assert code == 1 and "準備をしています" in out and reason in out
    assert not (launcher / "started.txt").exists()
