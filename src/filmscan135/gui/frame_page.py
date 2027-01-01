"""1コマずつ(GUI設計書3.3)。一覧、ネガと仕上がり、確定の欄、設定欄を並べる。"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QSizePolicy, QSplitter, QVBoxLayout, QWidget

from ..app.roll_session import Category
from ..imaging.strip import cut_size
from . import strings, theme
from .controller import Controller, FrameView, Show
from .frame_list import FrameList
from .parts import button, label, pane, row
from .pictures import to_image
from .quad_view import QuadView
from .result_view import ResultView
from .side_panel import SidePanel
from .strip_view import StripView

WIDE = 1.75  # 中央の幅が高さのこの倍を超えたら、ネガと仕上がりを左右に並べる
RESIZE_WAIT = 120  # 大きさの変更が落ち着いてから、仕上がりを描き直す [ミリ秒]

LEGEND = (f"<span style='color:{theme.OK}'>━</span> 検出した辺　<span style='color:{theme.WARN}'>╍</span> 推定した辺　"
          f"<span style='color:{theme.MANUAL}'>━</span> 手で動かした辺")


class FramePage(QSplitter):
    def __init__(self, controller: Controller):
        super().__init__(Qt.Orientation.Horizontal)
        self._controller = controller
        self._view: FrameView | None = None
        self._photo: tuple[object, QPixmap] | None = None

        self.frames = FrameList(controller)
        self.strip, self.result, self.quad = StripView(), ResultView(), QuadView()
        self.strip.moved.connect(controller.move)
        self.strip.edge_moved.connect(controller.move_edge)
        self.quad.changed.connect(controller.set_quad)
        legend = QWidget()
        self.how = label(strings.LEGEND_MOVE, "sub")
        legend.setLayout(row(self.how, label(LEGEND, "sub"), spacing=24))
        self.images = QSplitter(Qt.Orientation.Vertical)
        self.images.addWidget(pane(label("ネガ(傾きと反りを補正したもの)", "sub"), self.strip,
                                   legend))
        self.images.addWidget(pane(label("仕上がり", "sub"), self.result))
        self.images.setChildrenCollapsible(False)
        self.photo = pane(label("元の写真", "sub"), self.quad)
        self.photo.hide()

        self.name, self.badge, self.text = label("", "name"), label(), label("", "sub", wrap=True)
        self.text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.text.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.before, self.after = (button(text, lambda d=d: controller.step(d), tip=tip)
                                   for d, (text, tip) in zip((-1, 1), strings.STEP_SPOTS))
        self.corners = button(strings.CORNERS, self._toggle_corners, tip=strings.CORNERS_TIP)
        self.approve = button("この枠で確定", controller.approve, "primary", "Enter")
        words = QVBoxLayout()
        words.setSpacing(1)
        words.addLayout(row(self.name, self.badge, None, spacing=10))
        words.addWidget(self.text, 1)
        bar = QWidget(objectName="bar")
        bar.setMinimumHeight(94)
        bar.setLayout(row(words, self.corners, self.before, self.after, self.approve, margins=(14, 8, 14, 8)))
        bar.layout().setStretch(0, 1)

        middle = QWidget()
        v = QVBoxLayout(middle)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.images, 1)
        v.addWidget(self.photo, 1)
        v.addWidget(bar)

        self.side = SidePanel(controller)
        self.side.done.connect(self.focus_list)
        for w in (self.frames, middle, self.side):
            self.addWidget(w)
        self.setSizes([250, 1080, 280])
        for i, stretch in enumerate((0, 1, 0)):
            self.setStretchFactor(i, stretch)
        self.setChildrenCollapsible(False)

        for w in (self.frames.list, self.strip, self.quad):
            w.installEventFilter(self)
        self._resized = QTimer(self, singleShot=True, interval=RESIZE_WAIT)
        self._resized.timeout.connect(self._request_size)
        self.result.resized.connect(self._resized.start)
        controller.frames_changed.connect(self.refresh)
        controller.pictures.strip_changed.connect(self._picture_changed)
        controller.pictures.preview_changed.connect(self._picture_changed)
        controller.pictures.thumb_changed.connect(self._picture_changed)

    # ------------------------------------------------------------ 表示

    def _picture_changed(self, name: str) -> None:
        if name == self._controller.current:
            self.refresh()

    def refresh(self) -> None:
        """開いているコマを表示し直す。見えていないときは何もしない"""
        if not self.isVisible():
            return
        v = self._view = self._controller.view()
        if v is None:
            return
        pictures = self._controller.pictures
        self.photo.setVisible(v.show is Show.PHOTO)
        self.images.setVisible(v.show is not Show.PHOTO)
        if v.show is Show.PHOTO:
            self.quad.show_frame(v, self._photo_pixmap(v.name), self._waiting(v, "写真"))
        else:
            self.strip.show_frame(v, pictures.strip(v.name), self._waiting(v, "ネガ"))
            self.result.show_result(pictures.preview(v.name), self._waiting(v, "仕上がり"))
        color, mark = theme.MARKS[v.category]
        self.name.setText(v.title)
        self.badge.setText(f"<span style='color:{color};font-weight:600'>{f'{mark} {v.label}'.strip()}</span>")
        self.text.setText(v.text)
        self.how.setText(strings.LEGEND_EDGE if v.by_quad else strings.LEGEND_MOVE)
        for b, (text, tip) in zip((self.before, self.after), strings.STEP_QUADS if v.by_quad else strings.STEP_SPOTS):
            b.setText(text)
            b.setToolTip(tip)
            b.setVisible(v.by_quad or v.show is not Show.PHOTO)
            b.setEnabled(v.can_step)
        self.corners.setVisible(v.by_quad)
        self.corners.setEnabled(v.box is not None and v.can_rotate)
        self.corners.setText(strings.CORNERS_DONE if v.show is Show.PHOTO else strings.CORNERS)
        self.approve.setEnabled(v.can_approve)
        self.side.show_frame(v)
        self._request_size()

    def _toggle_corners(self) -> None:
        self._controller.set_corners(self._view is not None and self._view.show is not Show.PHOTO)

    def _waiting(self, v: FrameView, what: str) -> str:
        """画像がないときの文言"""
        if v.show is Show.NOTHING:
            a = self._controller.session.analysis(v.name)
            if a is not None:
                return a.error or ""
            return "解析を待っています…" if v.category is Category.ANALYZING else "まだ解析していません"
        if self._controller.pictures.is_broken(v.name):
            return "表示できませんでした"
        if v.box is None and what == "仕上がり":
            return ""
        return f"{what}を用意しています…"

    def _photo_pixmap(self, name: str) -> QPixmap | None:
        photo = self._controller.pictures.photo(name)
        if photo is None:
            return None
        if self._photo is None or self._photo[0] is not photo:
            self._photo = photo, QPixmap.fromImage(to_image(photo))
        return self._photo[1]

    def _request_size(self) -> None:
        """仕上がりを、見える大きさに合わせて描いてもらう"""
        v = self._view
        if v is None or v.box is None or not self.result.isVisible():
            return
        width, height = cut_size(v.box, v.perforation)
        area = self.result.area
        w, h = (area.height(), area.width()) if self._controller.session.turns(v.name) % 2 else (area.width(), area.height())
        inner, tall = cut_size(v.box, False)
        longer = max(1.0, tall / inner)  # ハーフ判では、幅方向の方が長い
        self._controller.pictures.set_size(min(w, h * width / height) * longer * self.devicePixelRatioF())

    def _arrange(self) -> None:
        w, h = self.images.width(), self.images.height()
        o = Qt.Orientation.Horizontal if w > WIDE * h else Qt.Orientation.Vertical
        if self.images.orientation() != o:
            self.images.setOrientation(o)
            self.images.setSizes([1000, 1000])

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        QTimer.singleShot(0, self, self._arrange)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        QTimer.singleShot(0, self, self._arrange)
        self.refresh()

    # ------------------------------------------------------------ キー

    def focus_list(self) -> None:
        self.frames.list.setFocus()

    def eventFilter(self, o: QObject, e: QEvent) -> bool:
        """← → と Enter は、一覧か画像に入力の対象があるときだけ効く。スライダーの操作中に枠を動かさないため"""
        if e.type() != QEvent.Type.KeyPress:
            return super().eventFilter(o, e)
        key = e.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self._controller.step(-1 if key == Qt.Key.Key_Left else 1)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not e.isAutoRepeat():  # 押したままで、次々に確定しないように
                self._controller.approve()
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and o is not self.frames.list:
            QApplication.sendEvent(self.frames.list, e)
        else:
            return super().eventFilter(o, e)
        return True
