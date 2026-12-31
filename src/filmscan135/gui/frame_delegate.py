"""コマ1つ分の描画。全コマの格子と、1コマずつの一覧の両方に使う。"""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from ..app.roll_session import Category
from . import theme
from .controller import Controller
from .result_view import fitted

NAME = Qt.ItemDataRole.UserRole  # コマの名前を入れる場所
ROW = QSize(150, 74)  # 一覧の1行。幅は下限で、ふだんは一覧の幅まで広がる


class FrameDelegate(QStyledItemDelegate):
    def __init__(self, controller: Controller, parent: QListWidget, grid: bool):
        super().__init__(parent)
        self.cell = 230  # 格子の1マスの幅
        self._controller = controller
        self._grid = grid

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(self.cell, int(self.cell * 0.86)) if self._grid else ROW

    def paint(self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        c, name = self._controller, index.data(NAME)
        category = c.session.category(name)
        color, mark = theme.MARKS[category]
        text = f"{mark} {c.label(name)}".strip()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        r = option.rect.adjusted(3, 2, -3, -2)
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.setPen(QPen(QColor(theme.FOCUS), 1.5) if selected else Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.SELECTED if selected else theme.PANEL if self._grid else "transparent"))
        p.drawRoundedRect(QRectF(r), 4, 4)
        if self._grid:
            box = QRect(r.x() + 8, r.y() + 8, r.width() - 16, r.height() - 38)
        else:
            box = QRect(r.x() + 6, r.y() + 5, 88, 60)
        if thumb := c.pictures.thumb(name):
            p.setOpacity(0.35 if category is Category.EXCLUDED else 1)
            p.drawPixmap(fitted(thumb.size(), box), thumb)
            p.setOpacity(1)
        else:
            p.setPen(QColor(theme.LINE))
            p.setBrush(QColor(theme.CANVAS))
            p.drawRect(box)
        bold = QFont(option.font)
        bold.setBold(True)
        left = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        if self._grid:
            line = QRect(box.x(), r.bottom() - 27, box.width(), 22)
            if category is Category.AUTO:
                text = ""
            used = QFontMetrics(option.font).horizontalAdvance(text) + 6 if text else 0
            p.setPen(QColor(color))
            p.setFont(option.font)
            p.drawText(line, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, text)
            self._name(p, bold, line.adjusted(0, 0, -used, 0), left, c.title(name))
        else:
            line = QRect(r.x() + 104, r.y() + 11, r.right() - r.x() - 108, 22)
            self._name(p, bold, line, left, c.title(name))
            p.setPen(QColor(color))
            p.setFont(option.font)
            p.drawText(line.translated(0, 22), left, text)
        p.restore()

    @staticmethod
    def _name(p: QPainter, font: QFont, r: QRect, flags, text: str) -> None:
        p.setFont(font)
        p.setPen(QColor(theme.TEXT))
        # 番号は後ろにあることが多いので、入りきらなければ前を省く
        p.drawText(r, flags, QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideLeft, r.width()))


def fill(view: QListWidget, names: list[str]) -> None:
    """並んでいるコマを入れ替える。知らせ(シグナル)は出さない"""
    view.blockSignals(True)
    view.clear()
    for n in names:
        item = QListWidgetItem()
        item.setData(NAME, n)
        view.addItem(item)
    view.blockSignals(False)


def names_in(view: QListWidget) -> list[str]:
    return [view.item(i).data(NAME) for i in range(view.count())]
