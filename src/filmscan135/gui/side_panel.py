"""1コマずつの画面の、右の設定欄。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QFrame, QScrollArea, QVBoxLayout, QWidget

from ..app.sidecar import BLACK, GAMMA, WHITE
from .controller import Controller, FrameView, Show
from .grid_view import name_perforation, roll_switches
from .parts import Slider, button, label, row
from .strings import TONE_ALL_LATER

TONES = (("gamma", "中間の明るさ", GAMMA), ("black", "黒の締まり", BLACK), ("white", "白の伸び", WHITE))


class SidePanel(QScrollArea):
    done = Signal()  # スライダーを離した

    def __init__(self, controller: Controller):
        super().__init__()
        self._controller = controller
        self._name: str | None = None  # 表示しているコマ
        self._gesture: object = object()
        inner = QWidget(objectName="side")
        inner.setMinimumWidth(262)
        inner.setMaximumWidth(320)
        v = QVBoxLayout(inner)
        v.setContentsMargins(14, 12, 14, 12)
        v.setSpacing(7)

        v.addWidget(label("向き", "heading"))
        self.turn = [button("↺ 90°", lambda: self._rotate(1), tip="Shift+R"), button("↻ 90°", lambda: self._rotate(3), tip="R"),
                     button("180°", lambda: self._rotate(2), tip="F")]
        self.rest = button("以降のコマも同じ向きにする", controller.rotate_rest)
        v.addLayout(row(*self.turn))
        v.addWidget(self.rest)
        v.addSpacing(12)

        v.addWidget(label("明るさ", "heading"))
        self.sliders: dict[str, Slider] = {}
        self._values = {}
        for key, text, (low, high) in TONES:
            slider, value = Slider(round(low * 100), round(high * 100)), label("", "sub")
            slider.setAccessibleName(text)
            slider.pressed.connect(self._new_gesture)
            slider.let_go.connect(self._released)
            slider.valueChanged.connect(self._tone_changer(key))
            self.sliders[key], self._values[key] = slider, value
            v.addLayout(row(label(text), None, value))
            v.addWidget(slider)
        self.tone_auto = button("自動に戻す", controller.reset_tone)
        self.tone_all = button("全コマに適用", controller.tone_to_all)
        v.addLayout(row(self.tone_auto, self.tone_all))
        v.addSpacing(12)

        v.addWidget(label("このコマ", "heading"))
        self.exclude = QCheckBox("書き出さない")
        self.exclude.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.exclude.clicked.connect(lambda on: controller.set_exclude([controller.current], on))
        self.reset = button("枠を自動検出に戻す", controller.reset, tip="手で動かした分を取り消します。確定も外れます。")
        v.addWidget(self.exclude)
        v.addWidget(self.reset)
        v.addSpacing(12)

        v.addWidget(label("フィルム全体(全コマ共通)", "heading"))
        self.perforation, self.mirror = roll_switches(controller)
        v.addWidget(self.perforation)
        v.addWidget(self.mirror)
        v.addStretch(1)
        self._info = label("", "sub", wrap=True)
        v.addWidget(self._info)

        self.setWidget(inner)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMinimumWidth(276)
        self.setMaximumWidth(330)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def show_frame(self, v: FrameView) -> None:
        if v.name != self._name:
            self._name = v.name
            self._new_gesture()
        for b in (*self.turn, self.rest):
            b.setEnabled(v.can_rotate)
        self.reset.setEnabled(v.can_reset)
        ready = self._controller.session.can_tone_all
        self.tone_all.setEnabled(ready)
        self.tone_all.setToolTip("" if ready else TONE_ALL_LATER)
        self.exclude.setChecked(v.excluded)
        r = self._controller.session.roll_settings
        name_perforation(self.perforation, v.by_quad)
        self.perforation.setChecked(r.include_perforation)
        self.mirror.setChecked(r.mirror)
        self._info.setText(v.info)
        gamma = v.auto_gamma if v.tone.gamma is None else v.tone.gamma
        if gamma is not None or v.show is Show.PHOTO:  # 四隅を指定するコマは、自動の値を画面では求めない
            self._show_value("gamma", gamma or 1.0)
        self._values["gamma"].setText(("自動 " if v.tone.gamma is None else "") + (f"{gamma:.2f}" if gamma is not None else ""))
        for key in ("black", "white"):
            value = getattr(v.tone, key)
            self._show_value(key, value)
            self._values[key].setText(f"{value * 100:+.0f}")

    def _show_value(self, key: str, value: float) -> None:
        slider = self.sliders[key]
        slider.blockSignals(True)
        slider.setValue(round(value * 100))
        slider.blockSignals(False)

    def _tone_changer(self, key: str) -> Callable[[int], None]:
        return lambda value: self._controller.set_tone((self._gesture, key), **{key: value / 100})

    def _new_gesture(self) -> None:
        """1回のドラッグと、同じコマの同じスライダーで続けて押したキーを、それぞれ「元に戻す」の1手にする"""
        self._gesture = object()

    def _released(self) -> None:
        self._new_gesture()
        self.done.emit()

    def _rotate(self, quarters: int) -> None:
        self._controller.rotate([self._controller.current], quarters)
