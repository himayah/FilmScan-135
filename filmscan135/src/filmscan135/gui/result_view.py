"""仕上がり。"""

from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from . import theme

MARGIN = 8  # 画像の周りの余白 [px]


def fitted(size: QSize, area: QRect) -> QRect:
    """縦横比を保って、area に収まる最大の大きさで中央に置く"""
    r = QRect(area.topLeft(), size.scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio))
    r.moveCenter(area.center())
    return r


class ResultView(QWidget):
    resized = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(240, 180)
        self._pixmap: QPixmap | None = None
        self._empty = ""

    def show_result(self, pixmap: QPixmap | None, empty: str = "") -> None:
        """empty: 画像がないときの文言"""
        self._pixmap, self._empty = pixmap, empty
        self.update()

    @property
    def area(self) -> QRect:
        return self.rect().adjusted(MARGIN, MARGIN, -MARGIN, -MARGIN)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.CANVAS))
        if self._pixmap is None:
            p.setPen(QColor(theme.SUB))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._empty)
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(fitted(self._pixmap.size(), self.area), self._pixmap)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.resized.emit()
