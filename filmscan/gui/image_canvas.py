"""画像表示・四隅操作ウィジェット（詳細設計書 7.3節）。"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsView,
)

from filmscan.core.models import QuadCorners

_HANDLE_RADIUS = 6.0
_FILM_AREA_COLOR = QColor(0, 200, 255)  # 水色
_IMAGE_AREA_COLOR = QColor(255, 220, 0)  # 黄色


class CornerHandleItem(QGraphicsEllipseItem):
    """ドラッグ中はitemChange()で軽量な視覚更新（枠線の追従）のみを行い、
    ProcessingSettingsへの反映（Undo積み＋プレビュー再描画）はmouseReleaseEvent()で
    ドラッグ完了時に一度だけ行う。

    以前の実装はitemChange()のたびに毎回ProcessingSettingsを更新していたため、
    1回のドラッグ操作中に発生する大量の中間位置それぞれがUndo履歴に積まれてしまい
    （1操作=1Undoの原則が崩れ、上限を超えると古い履歴＝ドラッグ開始前の状態が
    押し出されて消える）、かつ更新のたびにImageCanvas.set_overlay()が全ハンドルを
    作り直す過程で、ドラッグ中で自分自身がQtの内部的なマウスグラブの対象になっている
    最中のアイテムをシーンから削除するという再入が発生していた。"""

    def __init__(self, index: int, canvas: "ImageCanvas"):
        super().__init__(-_HANDLE_RADIUS, -_HANDLE_RADIUS, _HANDLE_RADIUS * 2, _HANDLE_RADIUS * 2)
        self._index = index
        self._canvas = canvas
        # 初期配置のsetPos()自体もitemChangeを発火させてしまうため、初期配置が完了する
        # までは発火を抑制するフラグ（ImageCanvas.set_overlay()が配置完了後にTrueにする）。
        self._emit_enabled = False
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setBrush(QBrush(QColor(255, 255, 255)))
        self.setPen(QPen(QColor(0, 0, 0)))
        self.setZValue(10)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange and self._emit_enabled:
            self._canvas._update_live_polygon(self._index, value)
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if self._emit_enabled:
            self._canvas.cornerMoved.emit(self._index, self.pos())


class ImageCanvas(QGraphicsView):
    cornerMoved = Signal(int, QPointF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)

        self._base_item: Optional[QGraphicsPixmapItem] = None
        self._film_area_item: Optional[QGraphicsPolygonItem] = None
        self._image_area_item: Optional[QGraphicsPolygonItem] = None
        self._corner_handles: list[CornerHandleItem] = []
        # ドラッグ中、ハンドルに追従させる枠線（film_area/image_areaのうち、
        # 現在ハンドルが表示されている方）。
        self._active_polygon_item: Optional[QGraphicsPolygonItem] = None

        self.show_film_area = True
        self.show_image_area = True

    def set_base_image(self, pixmap: QPixmap) -> None:
        if self._base_item is not None:
            self._scene.removeItem(self._base_item)
        self._base_item = QGraphicsPixmapItem(pixmap)
        self._base_item.setZValue(0)
        self._scene.addItem(self._base_item)
        self._scene.setSceneRect(QRectF(pixmap.rect()))

    def set_overlay(
        self,
        film_area: Optional[QuadCorners],
        image_area: Optional[QuadCorners],
        active_corners: Optional[QuadCorners],
    ) -> None:
        """film_area・image_areaの枠線を描画し、active_corners（現在ドラッグ対象の四隅）には
        CornerHandleItemを配置する。いずれかが未検出(None)の場合、対応する枠線は表示しない。"""
        self._clear_overlay()

        if film_area is not None and self.show_film_area:
            self._film_area_item = self._make_polygon_item(film_area, _FILM_AREA_COLOR)
            if active_corners is film_area:
                self._active_polygon_item = self._film_area_item

        if image_area is not None and self.show_image_area:
            self._image_area_item = self._make_polygon_item(image_area, _IMAGE_AREA_COLOR)
            if active_corners is image_area:
                self._active_polygon_item = self._image_area_item

        if active_corners is not None:
            points = active_corners.as_list()
            for index, (x, y) in enumerate(points):
                handle = CornerHandleItem(index, self)
                handle.setPos(x, y)
                handle._emit_enabled = True
                self._scene.addItem(handle)
                self._corner_handles.append(handle)

    def _update_live_polygon(self, index: int, new_pos: QPointF) -> None:
        """ドラッグ中の軽量な視覚更新。ProcessingSettings・Undo・プレビュー再描画には
        一切触れず、枠線の表示座標だけをハンドルに追従させる。"""
        if self._active_polygon_item is None:
            return
        polygon = self._active_polygon_item.polygon()
        polygon[index] = new_pos
        self._active_polygon_item.setPolygon(polygon)

    def _make_polygon_item(self, quad: QuadCorners, color: QColor) -> QGraphicsPolygonItem:
        polygon = QPolygonF([QPointF(x, y) for x, y in quad.as_list()])
        item = QGraphicsPolygonItem(polygon)
        pen = QPen(color)
        pen.setWidth(2)
        item.setPen(pen)
        item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        item.setZValue(5)
        self._scene.addItem(item)
        return item

    def _clear_overlay(self) -> None:
        for item in (self._film_area_item, self._image_area_item, *self._corner_handles):
            if item is not None:
                self._scene.removeItem(item)
        self._film_area_item = None
        self._image_area_item = None
        self._corner_handles = []
        self._active_polygon_item = None

    def wheelEvent(self, event) -> None:
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)
