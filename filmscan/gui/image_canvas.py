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
            value = self._canvas._clamp_handle_pos(value)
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
        # 表示上の回転のみを保持する状態。元画像の画素データ・検出枠座標
        # （ProcessingSettings）は一切変更せず、QGraphicsViewの表示変換（ビュー自体の
        # 回転）のみを操作する。縦長画像（撮影スタイル上ほとんどの画像がこれに該当する）を
        # 境界線補正する際、ウィンドウの横幅に対して画像が縦に長すぎるため左右に大きな
        # 余白ができ作業しづらいというユーザー指摘への対応（rotate_view_90()）。
        self._view_rotation_deg = 0

    def set_base_image(self, pixmap: QPixmap) -> None:
        if self._base_item is not None:
            self._scene.removeItem(self._base_item)
        self._base_item = QGraphicsPixmapItem(pixmap)
        self._base_item.setZValue(0)
        self._scene.addItem(self._base_item)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        # 回転ボタンで変更した表示回転は画像を切り替えても維持し、新しい画像を
        # 現在のビューポートへ改めてフィットさせる。
        self._fit_view()

    def rotate_view_90(self) -> None:
        """表示のみを90度回転する。画像データ・検出枠候補線（film_area/image_area）の
        座標はいずれもシーン座標系で保持されているため、ビュー自体を回転させれば
        画像・枠線・四隅ハンドルは常に連動して回転して見える。ドラッグ操作時の
        スクリーン座標→シーン座標変換もQGraphicsViewが自動的に処理するため、
        ハンドル操作（_clamp_handle_pos・_update_live_polygon・MainWindow側の
        _on_corner_moved）側の変更は不要。"""
        self.rotate(90)
        self._view_rotation_deg = (self._view_rotation_deg + 90) % 360
        self._fit_view()

    def _fit_view(self) -> None:
        """現在の表示回転を保ったまま、画像全体がビューポートに収まるよう
        スケールを合わせる。縦長画像を90度回転した際に生じていた左右の無駄な
        余白を解消する（回転後は画像が横長になり、ウィンドウの横幅を活かせる）。"""
        if self._base_item is None:
            return
        rect = self._scene.sceneRect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def set_overlay(
        self,
        film_area: Optional[QuadCorners],
        image_area: Optional[QuadCorners],
        active_corners: Optional[QuadCorners],
        original_size: tuple[int, int],
    ) -> None:
        """film_area・image_areaの枠線を描画し、active_corners（現在ドラッグ対象の四隅）には
        CornerHandleItemを配置する。いずれかが未検出(None)の場合、対応する枠線は表示しない。

        四隅座標（film_area・image_area・active_corners）は元画像のフル解像度座標系で
        渡される（詳細設計書7.3節・論点D5）。一方、シーンに表示されているのは
        generate_preview()で縮小されたプレビュー画像であるため、【実装時の修正】
        フル解像度座標をそのままシーン座標として使うと、プレビューの縮小率に応じて
        枠線・ハンドルが実際の画像上の位置から大きくずれる（元画像の長辺が
        DEFAULT_MAX_DIMENSIONを超える通常のスキャン画像では、台形が画像からはみ出し、
        ハンドルも画像外に見切れる）。original_size（元画像の(height, width)）と現在の
        シーン矩形（表示中のプレビュー画像のサイズ）の比率でフル解像度座標をスケーリング
        してから描画することで、この不一致を解消する。"""
        self._clear_overlay()

        original_h, original_w = original_size
        scene_rect = self._scene.sceneRect()
        scale_x = scene_rect.width() / original_w if original_w else 1.0
        scale_y = scene_rect.height() / original_h if original_h else 1.0

        def to_scene(quad: Optional[QuadCorners]) -> Optional[QuadCorners]:
            if quad is None:
                return None
            return QuadCorners.from_points(
                [(x * scale_x, y * scale_y) for x, y in quad.as_list()]
            )

        scene_film_area = to_scene(film_area)
        scene_image_area = to_scene(image_area)
        scene_active_corners = to_scene(active_corners)

        if scene_film_area is not None and self.show_film_area:
            self._film_area_item = self._make_polygon_item(scene_film_area, _FILM_AREA_COLOR)
            if active_corners is film_area:
                self._active_polygon_item = self._film_area_item

        if scene_image_area is not None and self.show_image_area:
            self._image_area_item = self._make_polygon_item(scene_image_area, _IMAGE_AREA_COLOR)
            if active_corners is image_area:
                self._active_polygon_item = self._image_area_item

        if scene_active_corners is not None:
            points = scene_active_corners.as_list()
            for index, (x, y) in enumerate(points):
                handle = CornerHandleItem(index, self)
                # 初期配置時もハンドル全体が画像内に収まるよう、中心位置をクランプする
                # （ユーザー要望：「コントローラは必ず画像内に来るようにして」）。
                clamped = self._clamp_handle_pos(QPointF(x, y))
                handle.setPos(clamped)
                handle._emit_enabled = True
                self._scene.addItem(handle)
                self._corner_handles.append(handle)

    def _clamp_handle_pos(self, pos: QPointF) -> QPointF:
        """ハンドル（半径_HANDLE_RADIUSの円）全体が画像（シーン矩形）内に収まるよう、
        中心座標を内側にクランプする。初期配置時とドラッグ中の両方から呼ばれる。"""
        rect = self._scene.sceneRect()
        if rect.width() <= 0 or rect.height() <= 0:
            return pos

        min_x, max_x = rect.left() + _HANDLE_RADIUS, rect.right() - _HANDLE_RADIUS
        if min_x > max_x:
            min_x = max_x = rect.center().x()
        min_y, max_y = rect.top() + _HANDLE_RADIUS, rect.bottom() - _HANDLE_RADIUS
        if min_y > max_y:
            min_y = max_y = rect.center().y()

        x = min(max(pos.x(), min_x), max_x)
        y = min(max(pos.y(), min_y), max_y)
        return QPointF(x, y)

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
