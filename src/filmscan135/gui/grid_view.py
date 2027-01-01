"""全コマ(GUI設計書3.2)。向き、裏返し、切り出す範囲を、まとめて決める。"""

from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QCheckBox, QComboBox, QListView, QListWidget, QVBoxLayout, QWidget

from . import strings
from .controller import Controller
from .frame_delegate import NAME, FrameDelegate, fill, names_in
from .parts import Slider, button, label, row

CELL = 150, 380  # 1マスの幅の範囲 [px]


def roll_switches(controller: Controller) -> tuple[QCheckBox, QCheckBox]:
    """パーフォレーションまで含める、裏返し。全コマと1コマずつの両方に置く"""
    perforation, mirror = QCheckBox(strings.PERFORATION), QCheckBox(strings.MIRROR)
    perforation.setToolTip(strings.PERFORATION_TIP)
    perforation.clicked.connect(controller.set_perforation)
    mirror.clicked.connect(controller.set_mirror)
    for x in (perforation, mirror):
        x.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    return perforation, mirror


def name_perforation(box: QCheckBox, by_quad: bool) -> None:
    """送り穴のないフィルムでは、「フィルムの縁まで含める」にする"""
    box.setText(strings.RIM if by_quad else strings.PERFORATION)
    box.setToolTip(strings.RIM_TIP if by_quad else strings.PERFORATION_TIP)


class GridView(QWidget):
    opened = Signal(str)  # ダブルクリックか Enter

    def __init__(self, controller: Controller):
        super().__init__()
        self._controller = controller
        self.grid = QListWidget()
        self._delegate = FrameDelegate(controller, self.grid, grid=True)
        self.grid.setItemDelegate(self._delegate)
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setSpacing(2)
        self.grid.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.grid.verticalScrollBar().setSingleStep(24)
        self.grid.itemDoubleClicked.connect(lambda item: self.opened.emit(item.data(NAME)))
        self.grid.itemSelectionChanged.connect(self._show_selection)
        self.grid.installEventFilter(self)

        self.turn = [button("↺ 左へ90°", lambda: self.rotate(1), tip="Shift+R"),
                     button("↻ 右へ90°", lambda: self.rotate(3), tip="R"), button("180°", lambda: self.rotate(2), tip="F")]
        self._selected = label("", "sub")
        self.perforation, self.mirror = roll_switches(controller)
        self.film = QComboBox()
        for key, text in strings.FILM.items():
            self.film.addItem(text, key)
        self.film.setToolTip(strings.FILM_TIP)
        self.film.setAccessibleName("フィルムの種類")
        self.film.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.film.activated.connect(lambda _: controller.set_format(self.film.currentData()))
        self.size_slider = Slider(*CELL)
        self.size_slider.setValue(self._delegate.cell)
        # Mac の書体は字の幅が広い。130 だと、いちばん小さいウィンドウで「パーフォレーションまで含める」が切れる
        self.size_slider.setFixedWidth(110 if sys.platform == "darwin" else 130)
        self.size_slider.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.size_slider.valueChanged.connect(self._resize_cells)
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 0)
        v.addLayout(row(*self.turn, label(" "), self._selected, None, label("フィルム", "sub"), self.film, self.perforation,
                        self.mirror, label("大きさ", "sub"), self.size_slider))
        v.addWidget(self.grid, 1)

        controller.session_changed.connect(self._fill)
        controller.frames_changed.connect(self._refresh)
        controller.pictures.thumb_changed.connect(lambda _: self.grid.viewport().update())

    def _fill(self) -> None:
        self._refresh()
        self._show_selection()

    def _take_names(self, names: list[str]) -> None:
        """並べ直す。ハーフ判では、解析が進むとコマが増えるので、選んでいるコマと見ている所を残す"""
        chosen, at = set(self.selected()), self.grid.verticalScrollBar().value()
        fill(self.grid, names)
        self.grid.blockSignals(True)
        for i, name in enumerate(names):
            if name in chosen:
                self.grid.item(i).setSelected(True)
        self.grid.blockSignals(False)
        self.grid.verticalScrollBar().setValue(at)

    def _refresh(self) -> None:
        s = self._controller.session
        if (names := s.names) != names_in(self.grid):
            self._take_names(names)
        self.film.setCurrentIndex(self.film.findData(s.roll_settings.film_format))
        for b in self.turn:
            b.setEnabled(s.ready)
        name_perforation(self.perforation, s.by_quad)
        self.perforation.setChecked(s.roll_settings.include_perforation)
        self.mirror.setChecked(s.roll_settings.mirror)
        self.grid.viewport().update()

    def _resize_cells(self, width: int) -> None:
        self._delegate.cell = width
        self.grid.doItemsLayout()

    def _show_selection(self) -> None:
        n = len(self.selected())
        self._selected.setText(f"{n}コマを選択中" if n else strings.SELECT)
        self._selected.setToolTip(strings.SELECT_TIP)

    def selected(self) -> list[str]:
        """並んでいる順"""
        chosen = {i.data(NAME) for i in self.grid.selectedItems()}
        return [n for n in names_in(self.grid) if n in chosen]

    def rotate(self, quarters: int) -> None:
        self._controller.rotate(self.selected(), quarters)

    def reveal(self, name: str) -> None:
        """見える所までスクロールする"""
        self.grid.scrollToItem(self.grid.item(names_in(self.grid).index(name)))

    def eventFilter(self, o: QObject, e: QEvent) -> bool:
        if o is self.grid and e.type() == QEvent.Type.KeyPress and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not e.isAutoRepeat() and self.grid.currentItem():
                self.opened.emit(self.grid.currentItem().data(NAME))
            return True
        return super().eventFilter(o, e)
