"""画面の部品を組み立てる、小さな関数。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLayout, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget

from . import strings


def label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    x = QLabel(text)
    x.setObjectName(name)
    x.setWordWrap(wrap)
    return x


def button(text: str, action: Callable[[], object], name: str = "", tip: str = "") -> QPushButton:
    """マウスで押しても、キー入力の対象を奪わない"""
    b = QPushButton(text)
    b.clicked.connect(lambda *_: action())
    b.setObjectName(name)
    b.setToolTip(tip)
    b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    b.setAutoDefault(False)  # ダイアログで Enter を押したとき、思わぬボタンが押されないように
    return b


def row(*items: QWidget | QLayout | None, margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 6) -> QHBoxLayout:
    """横に並べる。None は、伸びる余白"""
    h = QHBoxLayout()
    h.setContentsMargins(*margins)
    h.setSpacing(spacing)
    for x in items:
        if x is None:
            h.addStretch(1)
        elif isinstance(x, QLayout):
            h.addLayout(x)
        else:
            h.addWidget(x)
    return h


def pane(title: QLabel, content: QWidget, extra: QWidget | None = None) -> QWidget:
    """見出しの付いた欄"""
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(0)
    v.addLayout(row(title, None, *([extra] if extra else []), margins=(12, 5, 12, 5)))
    v.addWidget(content, 1)
    return w


class Slider(QSlider):
    """横のスライダー。設定欄をスクロールするときに値が変わらないよう、ホイールは受け取らない"""

    # Qt の sliderPressed と sliderReleased は、つまみ以外の所を押したときには出ない
    pressed = Signal()
    let_go = Signal()

    def __init__(self, low: int, high: int):
        super().__init__(Qt.Orientation.Horizontal)
        self.setRange(low, high)

    def mousePressEvent(self, e: QMouseEvent) -> None:
        self.pressed.emit()
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        super().mouseReleaseEvent(e)
        self.let_go.emit()

    def wheelEvent(self, e: QWheelEvent) -> None:
        e.ignore()


def ask(parent: QWidget | None, text: str, yes: str, no: str) -> bool:
    """2つの選択肢から選んでもらう。閉じたときは no"""
    box = _box(QMessageBox.Icon.Question, text, parent)
    accept = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
    refuse = box.addButton(no, QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(refuse)
    box.setEscapeButton(refuse)
    box.exec()
    return box.clickedButton() is accept


def tell(parent: QWidget | None, text: str) -> None:
    box = _box(QMessageBox.Icon.Warning, text, parent)
    box.addButton(QMessageBox.StandardButton.Ok)
    box.exec()


def _box(icon: QMessageBox.Icon, text: str, parent: QWidget | None) -> QMessageBox:
    """Mac でも OS の警告の画面を使わない。ボタンの並びは theme で決め、どちらの OS でも同じにする"""
    box = QMessageBox(icon, strings.APP, text, parent=parent)
    box.setOption(QMessageBox.Option.DontUseNativeDialog)
    return box
