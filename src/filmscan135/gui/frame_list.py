"""1コマずつの画面の、左の一覧と絞り込み。"""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from ..app.roll_session import Category
from . import strings
from .controller import Controller
from .frame_delegate import NAME, FrameDelegate, fill, names_in

FILTERS = (None, Category.REVIEW, Category.ESTIMATED, Category.MANUAL, Category.AUTO, Category.APPROVED, Category.EXCLUDED)


class FrameList(QWidget):
    def __init__(self, controller: Controller):
        super().__init__(objectName="left")
        self._controller = controller
        self.filter = QComboBox()
        for _ in FILTERS:
            self.filter.addItem("")
        self.filter.activated.connect(lambda i: (controller.set_filter(FILTERS[i]), self.list.setFocus()))
        self.list = QListWidget()
        self.list.setItemDelegate(FrameDelegate(controller, self.list, grid=False))
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.verticalScrollBar().setSingleStep(24)
        self.list.currentItemChanged.connect(self._open)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 0, 0)
        v.addWidget(self.filter)
        v.addWidget(self.list, 1)
        controller.frames_changed.connect(self.refresh)
        controller.pictures.thumb_changed.connect(lambda _: self.list.viewport().update())

    def _open(self, item: QListWidgetItem | None, _) -> None:
        if item is not None:  # 開くと一覧が並べ直されることがあるので、この一覧の処理が終わってから開く
            QTimer.singleShot(0, self, lambda name=item.data(NAME): self._open_now(name))

    def _open_now(self, name: str) -> None:
        if name in self._controller.session.names:
            self._controller.open(name)

    def refresh(self) -> None:
        c = self._controller
        counts, total = c.session.counts(), len(c.session.names)
        for i, category in enumerate(FILTERS):
            n = total if category is None else counts[category]
            self.filter.setItemText(i, f"{strings.LABELS[category] if category else 'すべて'}({n})")
            self.filter.model().item(i).setEnabled(category is None or n > 0)
        self.filter.setCurrentIndex(FILTERS.index(c.filter))
        names = c.listed()
        if names != names_in(self.list):
            fill(self.list, names)
        if c.current is not None and (row := names.index(c.current)) != self.list.currentRow():
            self.list.blockSignals(True)
            self.list.setCurrentRow(row)
            self.list.blockSignals(False)
        self.list.viewport().update()
