"""元の写真の上で、四隅を直接指定する(GUI設計書3.5)。送り穴が見つからなかったコマと、送り穴のないフィルム。"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from . import theme
from .controller import FrameView
from .result_view import MARGIN, fitted

GRAB = 24  # 丸をつかめる距離 [px]
RADIUS = 7

Points = list[tuple[float, float]]


class QuadView(QWidget):
    changed = Signal(object, object)  # 四隅(元の写真の座標。左上から時計回り)、ドラッグの目印

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(240, 180)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._photo: QPixmap | None = None
        self._view: FrameView | None = None
        self._empty = ""
        self._corner: int | None = None
        self._grab = QPointF()
        self._gesture: object = None

    def show_frame(self, view: FrameView, photo: QPixmap | None, empty: str = "") -> None:
        if self._view is None or view.name != self._view.name:
            self._corner = None
        self._view, self._photo, self._empty = view, photo, empty
        self.update()

    def _area(self) -> QRect:
        return fitted(QSize(*self._view.size), self.rect().adjusted(MARGIN, MARGIN, -MARGIN, -MARGIN))

    def _quad(self) -> Points:
        """まだ指定していなければ、写真の周りを少し空けた四角"""
        if self._view.quad is not None:
            return self._view.quad
        w, h = self._view.size
        return [(w * x, h * y) for x, y in ((0.15, 0.15), (0.85, 0.15), (0.85, 0.85), (0.15, 0.85))]

    def corners(self) -> list[QPointF]:
        """四隅の、画面の上の位置"""
        return [self._at(q) for q in self._quad()]

    def _at(self, q: tuple[float, float]) -> QPointF:
        """元の写真の座標の、画面の上の位置"""
        r, (w, h) = self._area(), self._view.size
        return QPointF(r.x() + q[0] / w * r.width(), r.y() + q[1] / h * r.height())

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.CANVAS))
        if self._photo is None:
            p.setPen(QColor(theme.SUB))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._empty)
            return
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(self._area(), self._photo)
        if not self._view.can_set_quad:
            return
        points = QPolygonF(self.corners())
        p.setPen(QPen(QColor(0, 0, 0, 170), 5))
        p.drawPolygon(points)
        p.setPen(QPen(QColor(theme.MANUAL), 2.2))
        p.drawPolygon(points)
        if self._view.outline:  # 近くの縁に合わせた枠
            p.setPen(QPen(QColor(theme.OK), 1.6))
            p.drawPolygon(QPolygonF([self._at(q) for q in self._view.outline]))
        p.setBrush(QColor(theme.MANUAL))
        for q in points:
            p.drawEllipse(q, RADIUS, RADIUS)

    def _corner_at(self, at: QPointF) -> int | None:
        far = [(q - at).manhattanLength() for q in self.corners()]
        i = min(range(4), key=far.__getitem__)
        return i if far[i] <= GRAB else None

    @property
    def _ready(self) -> bool:
        return self._photo is not None and self._view is not None and self._view.can_set_quad

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self._ready:
            self._corner, self._gesture = self._corner_at(e.position()), object()
            if self._corner is not None:
                self._grab = self.corners()[self._corner] - e.position()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if not self._ready:
            self.unsetCursor()
            return
        if self._corner is None:
            near = not e.buttons() and self._corner_at(e.position()) is not None
            self.setCursor(Qt.CursorShape.SizeAllCursor if near else Qt.CursorShape.ArrowCursor)
            return
        r, (w, h), at = self._area(), self._view.size, e.position() + self._grab
        quad = list(self._quad())
        quad[self._corner] = (min(max((at.x() - r.x()) / r.width(), 0), 1) * w, min(max((at.y() - r.y()) / r.height(), 0), 1) * h)
        self.changed.emit(quad, self._gesture)

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self._corner = None
