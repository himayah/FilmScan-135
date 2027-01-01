"""まっすぐにしたネガ(帯)と枠(GUI設計書5.2)。シーン座標はフィルム座標 (mm)。"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QFrame, QGraphicsScene, QGraphicsView

from ..core.models import DisplayStrip, EdgeSource, FrameBox
from ..imaging import constants as C
from ..imaging.pipeline import move_edges
from ..imaging.strip import Rim
from . import theme
from .controller import FrameView, Spot
from .pictures import to_image

GRAB = 9  # 辺をつかめる距離 [px]
MARGIN = 8  # 帯の周りの余白 [px]

_COLORS = {EdgeSource.MEASURED: (theme.OK, Qt.PenStyle.SolidLine), EdgeSource.MANUAL: (theme.MANUAL, Qt.PenStyle.SolidLine)}
_GUESSED = theme.WARN, Qt.PenStyle.DashLine


class StripView(QGraphicsView):
    moved = Signal(float, object)  # 枠の中心の行き先 u [mm]、ドラッグの目印
    edge_moved = Signal(str, float, object)  # 辺、ドラッグを始めてからの移動 [mm]、ドラッグの目印

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self._item = self.scene().addPixmap(QPixmap())
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._item.setScale(1 / C.STRIP_PPM)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setBackgroundBrush(QColor(theme.CANVAS))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMouseTracking(True)
        self.setMinimumHeight(180)
        self._strip: DisplayStrip | None = None
        self._view: FrameView | None = None
        self._empty = ""  # 帯がないときの文言
        self._hover: Spot | None = None
        self._drag: str | None = None  # 動かしている辺か、"frame"
        self._from = QPointF()
        self._grab = 0.0  # つかんだ所の、枠の中心からのずれ
        self._ghost: float | None = None  # 自由に動かしているときの、枠の中心
        self._gesture: object = None

    # ------------------------------------------------------------ 受け取って表示する

    def show_frame(self, view: FrameView, strip: DisplayStrip | None, empty: str = "") -> None:
        if self._view is None or view.name != self._view.name:
            self._hover = self._drag = self._ghost = None
        turned = self._view is None or view.flip != self._view.flip
        self._view, self._empty = view, empty
        if strip is not self._strip:
            self._strip = strip
            self._item.setPixmap(QPixmap.fromImage(to_image(strip.rgb)) if strip else QPixmap())
            if strip:
                self._item.setPos(strip.u0, strip.v0)
                self.scene().setSceneRect(self._item.sceneBoundingRect())
            turned = True
        if turned:
            self._fit()
        if self._hover is not None and not self._can_move:
            self._hover = None
        self.viewport().update()

    @property
    def _can_move(self) -> bool:
        return self._strip is not None and self._view is not None and self._view.position is not None and bool(self._view.spots)

    @property
    def _can_edit(self) -> bool:
        return self._strip is not None and self._view is not None and self._view.can_edit

    def _fit(self) -> None:
        if self._strip is None:
            return
        self.resetTransform()
        r = self.sceneRect()
        k = min((self.viewport().width() - 2 * MARGIN) / r.width(), (self.viewport().height() - 2 * MARGIN) / r.height())
        x, y = self._view.flip
        self.scale(-k if x else k, -k if y else k)
        self.centerOn(r.center())

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._fit()

    # ------------------------------------------------------------ 描く

    def drawForeground(self, p: QPainter, rect: QRectF) -> None:
        if self._strip is None or self._view is None:
            p.resetTransform()
            p.setPen(QColor(theme.SUB))
            p.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, self._empty)
            return
        v = self._view
        if v.box is None:
            return
        curves = _curves(v.box)
        cut = _outline(_cut(v.box, v.perforation) if v.perforation else curves)
        outside, inside = QPainterPath(), QPainterPath()
        outside.addRect(self.sceneRect())
        inside.addPolygon(cut)
        inside.closeSubpath()
        p.fillPath(outside.subtracted(inside), QColor(0, 0, 0, 120))
        p.setBrush(Qt.BrushStyle.NoBrush)
        if v.perforation:
            p.setPen(_pen(theme.TEXT, 1.6))
            p.drawPolygon(cut)
        target = self._hover and self._hover.box
        if self._ghost is not None:
            target = move_edges(v.box, dict.fromkeys("LR", self._ghost - v.position))
        if target:
            p.setPen(_pen("#ffffff", 1.5, Qt.PenStyle.DashLine))
            p.drawPolygon(_outline(_curves(target)))
        for (side, line), e in zip(curves.items(), (v.box.left, v.box.right, v.box.top, v.box.bottom)):
            color, style = _COLORS.get(e.source, _GUESSED)
            p.setPen(_pen(QColor(0, 0, 0, 170), 5))
            p.drawPolyline(line)
            p.setPen(_pen(color, 3.5 if self._drag == side else 2.2, style))
            p.drawPolyline(line)

    # ------------------------------------------------------------ 場所を調べる

    def _scene(self, e: QMouseEvent) -> QPointF:
        """整数に丸めずに、フィルム座標へ直す"""
        return self.viewportTransform().inverted()[0].map(e.position())

    def _edge_at(self, q: QPointF) -> str | None:
        """つかめる辺。いちばん近いもの"""
        b = self._view.box
        if not self._view.can_edit or b is None:
            return None
        grab = GRAB / abs(self.transform().m11())
        u, v = q.x(), q.y()
        across = _place(v, b.top.pos, b.bottom.pos)
        along = _place(u, b.left.pos, b.right.pos)
        beyond_v = (abs(across) - 1) * (b.bottom.pos - b.top.pos) / 2
        beyond_u = (abs(along) - 1) * (b.right.pos - b.left.pos) / 2
        s, t = np.clip(along, -1, 1), np.clip(across, -1, 1)
        near = {"L": (abs(u - b.left.at(t)), beyond_v), "R": (abs(u - b.right.at(t)), beyond_v),
                "T": (abs(v - b.top.at(s)), beyond_u), "B": (abs(v - b.bottom.at(s)), beyond_u)}
        found = {k: d for k, (d, beyond) in near.items() if d <= grab and beyond <= grab}
        return min(found, key=found.get) if found else None

    def _spot_at(self, q: QPointF) -> Spot | None:
        """その点が枠に入る位置のうち、今の位置に最も近いもの。今の位置のままでよければ None"""
        v = self._view
        around = [s for s in v.spots if _holds(s.box, q)] or [min(v.spots, key=lambda s: abs(s.u - q.x()))]
        spot = min(around, key=lambda s: abs(s.u - v.position))
        return None if abs(spot.u - v.position) <= C.PHASE_TOL else spot

    # ------------------------------------------------------------ 操作

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() != Qt.MouseButton.LeftButton or not (self._can_move or self._can_edit):
            return
        q = self._scene(e)
        self._gesture, self._from, self._hover = object(), q, None
        self._drag = self._edge_at(q)
        if self._drag is None and self._can_move:
            if _inside(self._view.box, q):
                self._drag, self._grab = "frame", q.x() - self._view.position
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            elif spot := self._spot_at(q):
                self.moved.emit(spot.u, self._gesture)
        self.viewport().update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if not (self._can_move or self._can_edit):
            self.viewport().unsetCursor()
            return
        q = self._scene(e)
        if self._drag == "frame":
            self._drag_frame(q.x() - self._grab, bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        elif self._drag:
            d = q - self._from
            self.edge_moved.emit(self._drag, d.x() if self._drag in "LR" else d.y(), self._gesture)
        elif not e.buttons():
            self._point(q)

    def _drag_frame(self, u: float, free: bool) -> None:
        """候補に吸着させながら動かす。free なら、行き先を破線で見せるだけにして、離したときに動かす"""
        low, high = self._view.spots[0].u, self._view.spots[-1].u
        self._ghost = min(max(u, low - C.PITCH), high + C.PITCH) if free else None
        if not free:
            spot = min(self._view.spots, key=lambda s: abs(s.u - u))
            if abs(spot.u - self._view.position) > C.PHASE_TOL:
                self.moved.emit(spot.u, self._gesture)
        self.viewport().update()

    def _point(self, q: QPointF) -> None:
        """押す前に、何が起きるかを示す"""
        side = self._edge_at(q)
        spot = None
        if side:
            cursor = Qt.CursorShape.SizeHorCursor if side in "LR" else Qt.CursorShape.SizeVerCursor
        elif not self._can_move:
            cursor = Qt.CursorShape.ArrowCursor
        elif _inside(self._view.box, q):
            cursor = Qt.CursorShape.OpenHandCursor
        else:
            spot = self._spot_at(q)
            cursor = Qt.CursorShape.PointingHandCursor if spot else Qt.CursorShape.ArrowCursor
        self.viewport().setCursor(cursor)
        if spot is not self._hover:
            self._hover = spot
            self.viewport().update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        ghost, self._ghost, self._drag = self._ghost, None, None
        if ghost is not None and self._can_move:
            self.moved.emit(ghost, self._gesture)
        self.viewport().unsetCursor()
        self.viewport().update()

    def leaveEvent(self, e: QEvent) -> None:
        self._hover = None
        self.viewport().update()

    def wheelEvent(self, e) -> None:
        e.ignore()


# ---------------------------------------------------------------- 枠の形


def _pen(color: str | QColor, width: float, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(QColor(color), width, style)
    pen.setCosmetic(True)  # 太さは画面の画素で決める
    return pen


def _place(x: float, low: float, high: float) -> float:
    """low を −1、high を +1 とした位置"""
    return (2 * x - low - high) / (high - low)


def _line(us, vs) -> QPolygonF:
    return QPolygonF([QPointF(float(u), float(v)) for u, v in zip(us, vs)])


def _curves(b: FrameBox) -> dict[str, QPolygonF]:
    t = np.linspace(-1, 1, 25)
    u = (b.left.pos + b.right.pos + t * (b.right.pos - b.left.pos)) / 2
    v = (b.top.pos + b.bottom.pos + t * (b.bottom.pos - b.top.pos)) / 2
    return {"L": _line(b.left.at(t), v), "R": _line(b.right.at(t), v), "T": _line(u, b.top.at(t)), "B": _line(u, b.bottom.at(t))}


def _cut(b: FrameBox, perforation: Rim) -> dict[str, QPolygonF]:
    """パーフォレーション(フィルムの縁)まで含めるときに、切り出す範囲(imaging.strip.frame_uv と同じ形)"""
    if type(perforation) is float:
        (u0, u1), (v0, v1) = ((lo.pos - perforation, hi.pos + perforation) for lo, hi in ((b.left, b.right), (b.top, b.bottom)))
        return {"L": _line((u0, u0), (v0, v1)), "R": _line((u1, u1), (v0, v1)), "T": _line((u0, u1), (v0, v0)), "B": _line((u0, u1), (v1, v1))}
    v = np.linspace(-C.EDGE, C.ROW_GAP + C.EDGE, 49)
    t = np.clip(_place(v, b.top.pos, b.bottom.pos), -1, 1)
    left, right = b.left.at(t), b.right.at(t)
    return {"L": _line(left, v), "R": _line(right, v), "T": _line((left[0], right[0]), (v[0], v[0])),
            "B": _line((left[-1], right[-1]), (v[-1], v[-1]))}


def _outline(c: dict[str, QPolygonF]) -> QPolygonF:
    return QPolygonF([*c["T"], *c["R"], *reversed(list(c["B"])), *reversed(list(c["L"]))])


def _holds(b: FrameBox, q: QPointF) -> bool:
    """長手方向で、枠の中か。枠より上や下でもよい"""
    t = float(np.clip(_place(q.y(), b.top.pos, b.bottom.pos), -1, 1))
    return b.left.at(t) <= q.x() <= b.right.at(t)


def _inside(b: FrameBox | None, q: QPointF) -> bool:
    if b is None:
        return False
    s = float(np.clip(_place(q.x(), b.left.pos, b.right.pos), -1, 1))
    return _holds(b, q) and b.top.at(s) <= q.y() <= b.bottom.at(s)
