"""画面のテストの共通部分。ウィンドウは画面に出さずに、本物のマウスとキーのイベントで操作する。"""

from __future__ import annotations

import faulthandler
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from synth import Scene, render

from filmscan135.app import batch
from filmscan135.gui import theme
from filmscan135.gui.controller import Controller
from filmscan135.gui.main_window import MainWindow
from filmscan135.imaging import constants as C
from filmscan135.imaging.pipeline import analyze

LEFT = Qt.MouseButton.LeftButton
NONE, SHIFT = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier
_BASE = dict(size=(1920, 1300), ppm=32.0)
HIGH1, WEAK1, TURNED, HIGH2, NOHOLE, WEAK2, HIGH3, HIGH4 = NAMES = [f"IMG_{i}.png" for i in range(1, 9)]
SCENES = {HIGH1: Scene(**_BASE), WEAK1: Scene(**_BASE, picture=(139.0, 0.6)), TURNED: Scene(**_BASE, angle=180),
          HIGH2: Scene(**_BASE, frame_center=1.05), WEAK2: Scene(**_BASE, picture=(138.5, 0.5)),
          HIGH3: Scene(**_BASE, frame_center=0.95), HIGH4: Scene(**_BASE, picture=(90.0, 25.0))}


def app() -> QApplication:
    a = QApplication.instance()
    if a is None:
        # Windows は、ウィンドウを作るときに無害な例外(0x8001010d)を内部で出す。記録が長くなるので拾わない
        faulthandler.disable()
        a = QApplication([])
        theme.dress(a)
    return a


def pause(ms: int = 0) -> None:
    """QTest.qWait は、待つ間ほかの Python のスレッドを動かさないので使わない"""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait(ready: Callable[[], object], seconds: float = 90) -> None:
    """seconds は、ほかのテストと同時に流して遅くなっても足りる長さ。条件が満たされれば、すぐ戻る"""
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "待っても終わらない"
        pause(5)


def make_photos(folder: Path) -> dict:
    """合成写真を書き、解析結果を返す"""
    folder.mkdir()

    def make(name: str):
        img = render(SCENES[name]) if name in SCENES else np.full((1300, 1920), 90, np.uint8)
        cv2.imencode(".png", img)[1].tofile(folder / name)  # imwrite は、日本語を含む場所に書けない
        return analyze(folder / name)

    with ThreadPoolExecutor(4) as ex:
        return dict(zip(NAMES, ex.map(make, NAMES)))


class FakeWorkers:
    """子プロセスの代わり。解析は用意した結果を返し、書き出しはこのプロセスの中で行う"""

    def __init__(self, analyses: dict):
        self.analyses = analyses
        self.before_analysis = lambda name: None  # 1枚ごとに、解析の前に呼ぶ
        self.before_export = lambda name: None

    def __call__(self) -> FakeWorkers:
        return self

    def __enter__(self) -> FakeWorkers:
        return self

    def __exit__(self, *_) -> None:
        pass

    def analyze(self, paths, cancel, fmt=C.FULL):
        for p in paths:
            self.before_analysis(p.name)
            if cancel.is_set():
                return
            found = self.analyses[p.name]
            for a in found if isinstance(found, list) else [found]:  # ハーフ判では、1枚に何コマもある
                yield replace(a, path=p)

    def decide(self, analyses, strips, known, cancel=None):
        for a in analyses:
            if cancel is not None and cancel.is_set():
                return
            yield a.frame_id, batch.decide_quad(a, strips, known)

    def export(self, jobs, settings, cancel):
        batch._stop = cancel
        for job in jobs:
            name = job.analysis.frame_id
            self.before_export(name)
            yield batch._export((job, settings)) or batch.ExportResult(name, batch.ExportStatus.CANCELLED)


def open_window(workers, folder: Path | None = None, size: tuple[int, int] = (1440, 900)) -> MainWindow:
    app()
    w = MainWindow(Controller(workers))
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.resize(*size)
    w.show()
    if folder is not None:
        w.open_folder(folder)
        settle(w)
    return w


def settle(w: MainWindow) -> None:
    """解析、再判定、開いているコマの画像が終わるまで待つ"""
    c = w.controller

    def done() -> bool:
        s = c.session
        if not s.ready or any(map(s.is_pending, s.names)) or c._asked:
            return False
        v, p = c.view(), c.pictures
        return v is None or v.box is None or p.is_broken(v.name) or p.strip(v.name) is not None and p._preview_current(v.name)

    pause(0)
    wait(done)
    pause(0)


def at(w: MainWindow, u: float, v: float) -> QPoint:
    """ネガの画面で、フィルム座標 (u, v) の見えている位置"""
    return w.frame.strip.mapFromScene(QPointF(u, v))


def hover(widget: QWidget, p: QPoint, buttons=Qt.MouseButton.NoButton, modifiers=NONE) -> None:
    e = QMouseEvent(QEvent.Type.MouseMove, QPointF(p), QPointF(widget.mapToGlobal(p)), Qt.MouseButton.NoButton, buttons, modifiers)
    QApplication.sendEvent(widget, e)


def drag(widget: QWidget, start: QPoint, end: QPoint, modifiers=NONE, steps: int = 6, release: bool = True) -> None:
    QTest.mousePress(widget, LEFT, modifiers, start)
    for i in range(1, steps + 1):
        hover(widget, start + (end - start) * i / steps, LEFT, modifiers)
    if release:
        QTest.mouseRelease(widget, LEFT, modifiers, end)


def key(widget: QWidget, k: Qt.Key, modifiers=NONE) -> None:
    QTest.keyClick(widget, k, modifiers)
