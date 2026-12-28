"""全コマ(GUI設計書3.2)。向き、裏返し、切り出す範囲を、まとめて決める。"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QCheckBox, QListView, QListWidget, QVBoxLayout, QWidget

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
        self.size_slider = Slider(*CELL)
        self.size_slider.setValue(self._delegate.cell)
        self.size_slider.setFixedWidth(130)
        self.size_slider.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.size_slider.valueChanged.connect(self._resize_cells)
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 0)
        v.addLayout(row(*self.turn, label(" "), self._selected, None, self.perforation, label("  "), self.mirror,
                        label("   大きさ", "sub"), self.size_slider))
        v.addWidget(self.grid, 1)

        controller.session_changed.connect(self._fill)
        controller.frames_changed.connect(self._refresh)
        controller.pictures.thumb_changed.connect(lambda _: self.grid.viewport().update())

    def _fill(self) -> None:
        names = self._controller.session.names
        if names != names_in(self.grid):
            fill(self.grid, names)
        self._refresh()
        self._show_selection()

    def _refresh(self) -> None:
        s = self._controller.session
        for b in self.turn:
            b.setEnabled(s.ready)
        self.perforation.setChecked(s.roll_settings.include_perforation)
        self.mirror.setChecked(s.roll_settings.mirror)
        self.grid.viewport().update()

    def _resize_cells(self, width: int) -> None:
        self._delegate.cell = width
        self.grid.doItemsLayout()

    def _show_selection(self) -> None:
        n = len(self.selected())
        self._selected.setText(f"{n}コマを選択中" if n else "コマを選んで向きをそろえます(Shift・Ctrlで複数選択、Ctrl+Aで全部)")
        self._selected.setToolTip("ダブルクリックか Enter で、1コマずつの画面に移ります")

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
