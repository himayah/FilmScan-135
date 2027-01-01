"""メインウィンドウ(GUI設計書3.1)。上部の欄、メニュー、画面の切り替え、知らせ、進み具合。"""

from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QActionGroup, QFontMetrics, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QProgressBar,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..app.roll_session import Category
from ..imaging.loader import SUFFIXES
from . import strings, theme
from .controller import Controller
from .export_dialog import ExportDialog
from .frame_page import FramePage
from .grid_view import GridView
from .memory import Memory
from .parts import ask, button, label, row, tell

log = logging.getLogger(__name__)

SMALLEST = QSize(1200, 720)
MESSAGE_TIME = 6000  # ステータスバーの文言を出しておく時間 [ミリ秒]


class MainWindow(QMainWindow):
    def __init__(self, controller: Controller | None = None):
        super().__init__()
        self.controller = c = controller or Controller()
        c.setParent(self)
        self._memory = Memory()
        self.setMinimumSize(SMALLEST)
        self.grid, self.frame = GridView(c), FramePage(c)
        self._build()
        self._menus()
        self.grid.opened.connect(self.open_frame)
        c.session_changed.connect(self._session_changed)
        c.frames_changed.connect(self._refresh)
        c.progress_changed.connect(self._refresh)
        c.restored.connect(self._restored)
        c.message.connect(lambda text: self.statusBar().showMessage(text, MESSAGE_TIME))
        c.error.connect(lambda text: tell(self, text))
        self._restore_size()
        self._refresh()

    # ------------------------------------------------------------ 組み立て

    def _build(self) -> None:
        c = self.controller
        self.open_button = button("フォルダを開く", self.choose_folder, tip=f"{strings.CTRL}O")
        self.folder = label("", "sub")
        self.tabs = [button(text, lambda i=i: self.show_page(i), "tab") for i, text in enumerate(("全コマ", "1コマずつ"))]
        group = QButtonGroup(self)
        for t in self.tabs:
            t.setCheckable(True)
            group.addButton(t)
        self.tabs[0].setChecked(True)
        self.count = label("", "sub")
        self.stop = button("中止", c.stop_analysis, "small")
        self.resume = button("解析を再開", c.start_analysis, "small")
        self.export_button = button("書き出す…", self.export, "primary", tip=f"{strings.CTRL}E")
        bar = QWidget(objectName="bar")
        bar.setLayout(row(self.open_button, self.folder, label(" "), *self.tabs, None, self.count, self.stop, self.resume,
                          self.export_button, margins=(12, 4, 12, 4), spacing=8))
        self.progress = QProgressBar()
        self.progress.setFixedHeight(4)
        self.progress.setTextVisible(False)

        self.notice = QWidget(objectName="notice")
        self.notice_text = label("", wrap=True)
        self.notice_close = button("閉じる", c.close_notices, "small")
        self.notice.setLayout(row(self.notice_text, self.notice_close, margins=(14, 6, 12, 6), spacing=12))
        self.notice.layout().setStretch(0, 1)

        self.start, self.empty = self._start_page(), self._empty_page()
        self.pages = QStackedWidget()
        for w in (self.grid, self.frame, self.start, self.empty):
            self.pages.addWidget(w)
        self.pages.setCurrentWidget(self.start)

        root = QWidget(objectName="root")
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        for w in (bar, self.progress, self.notice):
            v.addWidget(w)
        v.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.statusBar()

    def _start_page(self) -> QWidget:
        words = label(strings.CONDITIONS, wrap=True)
        words.setMaximumWidth(560)
        words.setMinimumWidth(560)
        self._recent_box = QVBoxLayout()
        self._recent_box.setSpacing(6)
        return _centered(label("白黒ネガの写真を、ポジ画像にします", "name"), words,
                         row(button("フォルダを開く", self.choose_folder, "primary"), None), self._recent_box)

    def _empty_page(self) -> QWidget:
        return _centered(label("画像が見つかりませんでした", "name"),
                         label(f"{strings.FORMATS}\nフォルダの中のフォルダは調べません。", "sub"),
                         row(button("別のフォルダを開く", self.choose_folder), None))

    def _menus(self) -> None:
        c, m = self.controller, self.menuBar()
        file = m.addMenu("ファイル")
        file.addAction("フォルダを開く…", QKeySequence("Ctrl+O"), self.choose_folder)
        self.recent_menu = file.addMenu("最近使ったフォルダ")
        file.addSeparator()
        self.export_action = file.addAction("書き出す…", QKeySequence("Ctrl+E"), self.export)
        file.addSeparator()
        file.addAction("終了", self.close)
        edit = m.addMenu("編集")
        self.undo_action = edit.addAction("元に戻す", QKeySequence("Ctrl+Z"), c.undo)
        self.redo_action = edit.addAction("やり直す", QKeySequence("Ctrl+Y"), c.redo)
        if sys.platform == "darwin":  # Mac で一般的な ⇧⌘Z を、メニューに出す。⌘Y も使える
            self.redo_action.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        film = m.addMenu("フィルム")
        group = QActionGroup(self)
        self.film_actions = {}
        for name, text in strings.FILM.items():  # 「全コマ」の選択欄と同じもの
            a = self.film_actions[name] = group.addAction(film.addAction(text, lambda n=name: self._choose_film(n)))
            a.setCheckable(True)
            a.setToolTip(strings.FILM_TIP)
        film.setToolTipsVisible(True)
        film.addSeparator()
        self.reanalyze_action = film.addAction("解析し直す", c.reanalyze)
        for key, quarters in (("R", 3), ("Shift+R", 1), ("F", 2)):
            QShortcut(QKeySequence(key), self, lambda q=quarters: self._rotate(q))
        self._show_recent()

    def _choose_film(self, name: str) -> None:
        self.controller.set_format(name)
        self._refresh()  # 変えられなかったときは、印を元に戻す

    def _show_recent(self) -> None:
        folders = self._memory.recent
        self.recent_menu.clear()
        self.recent_menu.setEnabled(bool(folders))
        while self._recent_box.count():
            self._recent_box.takeAt(0).widget().deleteLater()
        if folders:
            self._recent_box.addWidget(label("最近使ったフォルダ", "sub"))
        for p in folders:
            self.recent_menu.addAction(str(p), lambda p=p: self.open_folder(p))
            b = button(QFontMetrics(self.font()).elidedText(str(p), Qt.TextElideMode.ElideMiddle, 520), lambda p=p: self.open_folder(p),
                       tip=str(p))
            self._recent_box.addWidget(b, 0, Qt.AlignmentFlag.AlignLeft)

    def _restore_size(self) -> None:
        saved = self._memory.geometry
        if saved is None or not self.restoreGeometry(saved):
            screen = QGuiApplication.primaryScreen().availableSize()
            self.resize(min(1600, screen.width()), min(940, screen.height() - 40))

    # ------------------------------------------------------------ フォルダ

    def choose_folder(self) -> None:
        recent = self._memory.recent
        session = self.controller.session
        start = session.folder.parent if session else recent[0].parent if recent else Path.home()
        dialog = photo_dialog(self, start)
        if dialog.exec():
            self.open_folder(Path(dialog.selectedFiles()[0]).parent)
        dialog.deleteLater()

    def open_folder(self, folder: Path) -> None:
        if not self._saved("フォルダを切り替える") or not self.controller.open_folder(folder):
            return
        self._memory.add_recent(folder)
        self._show_recent()

    def _saved(self, action: str) -> bool:
        """設定を保存する。できなければ、続けてよいかを確かめる"""
        error = self.controller.save()
        return error is None or ask(self, f"{error}。\nこのまま続けると、枠や向きの変更が失われます。", f"保存せずに{action}", "戻る")

    def _session_changed(self) -> None:
        s = self.controller.session
        self.setWindowTitle(f"{s.folder.name or s.folder} - {strings.APP}")
        self.folder.setText(QFontMetrics(self.folder.font()).elidedText(s.folder.name or str(s.folder), Qt.TextElideMode.ElideMiddle, 220))
        self.folder.setToolTip(str(s.folder))
        if not s.photos:
            self.pages.setCurrentWidget(self.empty)
        elif self.pages.currentWidget() is not self.frame or self.controller.current is None:
            self.show_page(0)

    # ------------------------------------------------------------ 画面の切り替え

    def show_page(self, i: int) -> None:
        """0=全コマ、1=1コマずつ"""
        s = self.controller.session
        if s is None or not s.photos:
            return
        self.tabs[i].setChecked(True)
        if i:
            self.controller.open_any()
            self.pages.setCurrentWidget(self.frame)
            self.frame.focus_list()
        else:
            self.pages.setCurrentWidget(self.grid)
            self.grid.grid.setFocus()

    def open_frame(self, name: str) -> None:
        self.controller.open(name)
        self.show_page(1)

    def show_category(self, category: Category) -> None:
        """その区分のコマに絞り込んで見せる"""
        self.show_page(1)
        self.controller.set_filter(category)

    # ------------------------------------------------------------ 表示

    def _refresh(self) -> None:
        c, s = self.controller, self.controller.session
        opened = s is not None and bool(s.photos)
        busy = opened and s.analyzing
        for t in self.tabs:
            t.setEnabled(opened)
        for x in (self.export_button, self.export_action):
            x.setEnabled(opened and s.ready)
        self.reanalyze_action.setEnabled(s is not None)
        for name, a in self.film_actions.items():
            a.setEnabled(opened)
            a.setChecked(opened and name == s.roll_settings.film_format)
        self.undo_action.setEnabled(opened and s.can_undo)
        self.redo_action.setEnabled(opened and s.can_redo)
        self.progress.setVisible(busy)
        self.stop.setVisible(busy and not (opened and c.deciding))
        self.stop.setEnabled(not c.stopping)
        self.resume.setVisible(opened and not busy and bool(s.not_analyzed))
        self.count.setText(self._count_text() if opened else "")
        if busy:
            done, total = c.progress
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        notices = c.notices()
        self.notice.setVisible(bool(notices))
        self.notice_text.setText("\n".join(n.text for n in notices))
        self.notice_close.setVisible(any(not n.lasting for n in notices))

    def _count_text(self) -> str:
        c, s = self.controller, self.controller.session
        done, total = c.progress
        if c.deciding:
            return strings.DECIDING
        if s.analyzing:
            return "中止しています…" if c.stopping else f"解析しています {done} / {total}"
        counts = s.counts()
        n, left = counts[Category.REVIEW], len(s.not_analyzed)
        text = (f"<span style='color:{theme.WARN}'>! 要確認 {n}</span>" if n
                else f"<span style='color:{theme.OK}'>✓ 要確認なし</span>")
        return f"{len(s.names)}コマ　{text}" + (f"　未解析 {left}枚" if left else "")

    # ------------------------------------------------------------ 操作

    def _rotate(self, quarters: int) -> None:
        if self.pages.currentWidget() is self.grid:
            self.grid.rotate(quarters)
        elif self.pages.currentWidget() is self.frame and self.controller.current:
            self.controller.rotate([self.controller.current], quarters)

    def _restored(self, names: list[str]) -> None:
        """元に戻したコマが見えていなければ、そこへ移る"""
        if self.pages.currentWidget() is self.grid:
            self.grid.reveal(names[0])
        elif self.controller.current not in names:
            self.controller.open(names[0])

    def export(self) -> None:
        s = self.controller.session
        if s is None or not s.ready:
            return
        dialog = self.export_dialog()
        dialog.exec()
        dialog.deleteLater()

    def export_dialog(self) -> ExportDialog:
        dialog = ExportDialog(self.controller, self)
        dialog.wanted.connect(self.show_category)
        return dialog

    # ------------------------------------------------------------ 終了

    def closeEvent(self, e) -> None:
        c = self.controller
        if c.exporting and not ask(self, "書き出しの途中です。中止して終了しますか?", "中止して終了", "戻る") or not self._saved("終了"):
            e.ignore()
            return
        self._memory.geometry = self.saveGeometry()
        self.hide()  # 裏の計算が止まるまで、少し待つことがある
        c.shutdown()
        e.accept()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if sys.platform == "darwin":  # theme.dress が、アプリ全体を暗い表示にしている
            return
        try:  # タイトルバーも暗くする
            on = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(self.winId())), 20, ctypes.byref(on), 4)
        except (AttributeError, OSError) as ex:
            log.info("タイトルバーの色を変えられない: %s", ex)


def photo_dialog(parent: QWidget | None, start: Path) -> QFileDialog:
    """写真を1枚選んでもらう画面。開くのは、その写真のフォルダ。

    フォルダを選ぶ画面は、Windows では中の写真が見えない。Mac では題が出ないので、することはボタンでも示す
    """
    d = QFileDialog(parent, strings.PICK_PHOTO, str(start))
    d.setFileMode(QFileDialog.FileMode.ExistingFile)
    d.setNameFilter(f"写真 ({' '.join(f'*{s}' for s in SUFFIXES)})")  # 大文字と小文字は、どちらの OS でも区別されない
    d.setLabelText(QFileDialog.DialogLabel.Accept, strings.OPEN_FOLDER)
    return d


def _centered(*items) -> QWidget:
    """まとめて中央に置く"""
    v = QVBoxLayout()
    v.setSpacing(16)
    for x in items:
        v.addWidget(x) if isinstance(x, QWidget) else v.addLayout(x)
    h = QHBoxLayout()
    h.addStretch(1)
    h.addLayout(v)
    h.addStretch(1)
    w = QWidget()
    outer = QVBoxLayout(w)
    outer.addStretch(1)
    outer.addLayout(h)
    outer.addStretch(2)
    return w
