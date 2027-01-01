"""画面に出す画像の用意と、キャッシュ(GUI設計書6.2、6.3)。

足りないものは、頼まれた順ではなく、その時の状態から選ぶ(_next_front、_next_back)。スレッドが空くたびに
選び直すので、続けて操作しても古い計算がたまらない。計算中に状態が変わった結果は、stamp が合わないので捨てる。

仕上がりとサムネイルは、裏返しと回転をする前の画像で覚える。裏返しと回転では計算し直さない。
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage, QPixmap

from ..app.batch import free_memory_gb, worker_count
from ..app.roll_session import RollSession, Stamp
from ..core.models import DisplayStrip, FilmMap, FrameAnalysis, FrameBox, ToneParams
from ..imaging import constants as C
from ..imaging.loader import load_rgb
from ..imaging.render import finish, make_display_strip, render_preview, render_quad, rough_positive, shrink_strip, valid_quad
from ..imaging.strip import rim
from ..imaging.tone import measure_tone
from .workers import Pool

log = logging.getLogger(__name__)

STRIPS = 10  # 帯を覚えておくコマ数。1枚約27MB
SMALLS = 100  # サムネイル用に縮めた帯を残すコマ数。1枚約1.8MB。超えた分は、描き直すたびに写真を読む
THUMB = 400  # サムネイルの長辺 [px]。全コマ画面の最大の大きさ(380)に合わせる
PHOTO = 1600  # 四隅を指定する画面の、元の写真の長辺 [px]
PREVIEW = 480, 1480  # 仕上がりの長辺の範囲 [px]。上限は帯の解像度(40px/mm × 36.9mm)
STEP = 40  # 仕上がりの長辺を、この刻みに切り上げる。ウィンドウの大きさを少し変えるたびに描き直さないため


def to_image(a: np.ndarray) -> QImage:
    """グレー(高さ×幅)か RGB の uint8"""
    a = np.ascontiguousarray(a)
    form = QImage.Format.Format_Grayscale8 if a.ndim == 2 else QImage.Format.Format_RGB888
    return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], form).copy()


def _to_8bit(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _shrink(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    k = long_side / max(h, w)
    if k >= 1:
        return img
    return cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True, eq=False)
class _Picture:
    """仕上がりかサムネイル。img が None なら、作れなかった(同じ状態の間は、作り直さない)"""

    stamp: Stamp | None  # None=解析中の仮のもの
    img: np.ndarray | None
    size: int = 0  # 頼んだ長辺


@dataclass(frozen=True, eq=False)
class _Made:
    strip: DisplayStrip | None  # None=縮めた帯だけで足りた
    tone: tuple[FrameBox, ToneParams, FilmMap] | None = None
    img: np.ndarray | None = None
    small: DisplayStrip | None = None


class Pictures(QObject):
    strip_changed = Signal(str)  # 帯か、元の写真
    preview_changed = Signal(str)
    thumb_changed = Signal(str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._front = Pool(2, self)  # 開いているコマ
        self._back = Pool(1, self)  # 先読みとサムネイル
        self._session: RollSession | None = None
        self._current: str | None = None
        self._size = PREVIEW[0]
        self.corners = False  # 送り穴のないフィルムで、四隅を指定する画面を開いている
        self._forget()

    def _forget(self) -> None:
        self._strips: OrderedDict[str, DisplayStrip] = OrderedDict()
        self._smalls: dict[str, DisplayStrip] = {}  # 縮めた帯。サムネイルを、写真を読まずに描き直す
        self._photos: OrderedDict[str, np.ndarray] = OrderedDict()
        self._tones: dict[str, tuple[FrameBox, ToneParams, FilmMap]] = {}
        self._previews: OrderedDict[str, _Picture] = OrderedDict()
        self._thumbs: dict[str, _Picture] = {}
        self._pixmaps: dict[tuple[str, str], tuple[tuple, QPixmap]] = {}
        self._broken: set[str] = set()  # 帯か元の写真を作れなかったコマ
        self._front_busy: set[str] = set()
        self._back_busy: set[str] = set()

    def close(self) -> None:
        self._front.close()
        self._back.close()

    # ------------------------------------------------------------ 状態を受け取る

    def reset(self, session: RollSession | None) -> None:
        """フォルダを開いた、または解析し直す"""
        self._session, self._current, self.corners = session, None, False
        self._forget()
        cpus = os.cpu_count() or 1
        self._back.set_threads(min(3, max(1, cpus // 2), worker_count(free_memory_gb(), cpus)))

    def open(self, name: str) -> None:
        self._current = name
        self._broken.discard(name)  # 開き直したら、もう一度試す
        if name in self._previews and self._previews[name].img is None:
            self._drop_preview(name)
        for cache in (self._strips, self._photos, self._previews):
            if name in cache:
                cache.move_to_end(name)
        self.refresh()

    def set_size(self, long_side: float) -> None:
        """仕上がりを表示する大きさ(画像の部分の、長辺の画素数)"""
        size = int(np.clip(np.ceil(long_side / STEP) * STEP, *PREVIEW))
        if size != self._size:
            self._size = size
            self.refresh()

    def add_rough(self, a: FrameAnalysis) -> None:
        """解析が終わったコマの、仮のサムネイル"""
        img = rough_positive(a, THUMB)
        if img is not None:
            self._thumbs[a.frame_id] = _Picture(None, _to_8bit(img))
            self.thumb_changed.emit(a.frame_id)

    def refresh(self) -> None:
        """状態が変わるたびに呼ぶ。足りない画像を、裏で作り始める"""
        s = self._session
        if s is None:
            return
        while len(self._front_busy) < self._front.threads and (task := self._next_front()):
            self._start(self._front, self._front_busy, *task)
        while len(self._back_busy) < self._back.threads and (task := self._next_back()):
            self._start(self._back, self._back_busy, *task)

    def _start(self, pool: Pool, busy: set[str], name: str, work: Callable[[], object],
               take: Callable[[object], None], fail: Callable[[], None]) -> None:
        busy.add(name)

        def done(result: object, error: Exception | None) -> None:
            if busy is not self._front_busy and busy is not self._back_busy:
                return  # 別のフォルダを開いた、または解析し直した
            busy.discard(name)
            fail() if error else take(result)
            self.refresh()

        pool.submit(work, done)

    # ------------------------------------------------------------ 次に作るもの

    def _next_front(self) -> tuple | None:
        """開いているコマの、帯(四隅を指定するコマは元の写真)、続けて仕上がり"""
        name, s = self._current, self._session
        if name is None or name in self._front_busy or name in self._broken or (a := s.analysis(name)) is None:
            return None
        if self.wants_photo(name) and a.size is not None and name not in self._photos:
            return name, lambda: _shrink(load_rgb(a.path), PHOTO), lambda x: self._take_photo(name, x), lambda: self._fail(name)
        if self.is_photo(name) or a.map is None or s.by_quad and s.is_pending(name):
            return None
        if self.strip(name) is None:
            return name, lambda: _Made(make_display_strip(a.path, a)), lambda m: self._take(name, m), lambda: self._fail(name)
        return None if self._preview_current(name) else self._preview_task(name)

    def _next_back(self) -> tuple | None:
        """先読み、続けてサムネイル"""
        s, now = self._session, self._current
        if not s.ready or now is not None and (now in self._front_busy):
            return None
        if now is not None:
            names = s.names
            i = names.index(now)
            for n in dict.fromkeys(x for x in (*names[i + 1:i + 2], s.next_review(now), *names[max(i - 1, 0):i]) if x):
                if n != now and n not in self._back_busy | self._front_busy | self._broken and s.box(n) is not None \
                        and not self._prepared(n):
                    return self._preview_task(n)
        for n in s.names:
            if n not in self._back_busy and not self._thumb_current(n) and (task := self._thumb_task(n)):
                return task
        return None

    def _preview_task(self, name: str) -> tuple | None:
        s, box = self._session, self._session.box(name)
        if box is None or s.is_pending(name):  # 再判定を待つ間の枠は、前のもの
            return None
        stamp, size = s.stamp(name), self._size
        make = self._render(name, box, size)

        def take(m: _Made) -> None:
            self._take(name, m)
            self._keep_preview(name, _Picture(stamp, m.img, size))

        return name, make, take, lambda: self._keep_preview(name, _Picture(stamp, None, size))

    def _render(self, name: str, box: FrameBox, size: int) -> Callable[[], _Made]:
        """帯 → 階調 → 仕上がり。もうあるものは作らない。サムネイル(THUMB)は、いつも縮めた帯から描く"""
        s = self._session
        a, strip, known = s.analysis(name), self.strip(name), self._tones.get(name)
        kept = self._smalls.get(name)
        if kept is not None and kept.map is not a.map:
            kept = None
        tone, perforation = s.settings(name).tone, rim(a, s.roll_settings.include_perforation)

        def work() -> _Made:
            p = known[1] if known and known[0] == box and known[2] is a.map else None
            d = strip
            if d is None and not (size == THUMB and kept and p):
                d = make_display_strip(a.path, a)
            p = p or measure_tone(d, box)
            small = kept or shrink_strip(d)
            img = render_preview(small if size == THUMB else d, box, p, tone, perforation, size)
            return _Made(d, (box, p, a.map), _to_8bit(img), small)

        return work

    def _thumb_task(self, name: str) -> tuple | None:
        s, a = self._session, self._session.analysis(name)
        if a is None or a.size is None or s.is_pending(name):
            return None
        stamp, box = s.stamp(name), s.box(name)
        if box is not None:
            preview = self._previews.get(name)
            if preview and preview.stamp == stamp and preview.img is not None:
                self._keep_thumb(name, _Picture(stamp, _shrink(preview.img, THUMB)))
                return None
            make = self._render(name, box, THUMB)

            def take(m: _Made) -> None:  # 帯は、縮めたものだけを覚える。開いたコマと先読みの帯を追い出さないため
                self._learn(name, m)
                self._keep_thumb(name, _Picture(stamp, m.img))

            return name, make, take, lambda: self._keep_thumb(name, _Picture(stamp, None))
        if not self.is_photo(name):
            return None
        quad, tone = s.settings(name).quad_px, s.settings(name).tone

        def work() -> np.ndarray:
            if quad is not None and not s.by_quad and valid_quad(quad):
                scale = THUMB / max(np.ptp(np.array(quad), 0))
                return _to_8bit(render_quad(a.path, quad, tone, scale, (a.format or C.FULL).quad_aspect))
            return _shrink(load_rgb(a.path), THUMB)

        return name, work, lambda x: self._keep_thumb(name, _Picture(stamp, x)), lambda: self._keep_thumb(name, _Picture(stamp, None))

    # ------------------------------------------------------------ 結果を受け取る

    def _learn(self, name: str, m: _Made) -> None:
        if m.tone:
            self._tones[name] = m.tone
        if m.small and (name in self._smalls or len(self._smalls) < SMALLS):
            self._smalls[name] = m.small

    def _take(self, name: str, m: _Made) -> None:
        self._learn(name, m)
        a = self._session.analysis(name)
        if m.strip is None or a is None or m.strip.map is not a.map:  # 計算している間に、四角形が変わったか、解析の結果を捨てた
            return
        if self.strip(name) is not None:
            return
        self._strips[name] = m.strip
        while len(self._strips) > STRIPS:
            self._strips.pop(next(n for n in self._strips if n not in (self._current, name)))
        self.strip_changed.emit(name)

    def _take_photo(self, name: str, img: np.ndarray) -> None:
        self._photos[name] = img
        while len(self._photos) > STRIPS:
            self._photos.popitem(last=False)
        self.strip_changed.emit(name)

    def _fail(self, name: str) -> None:
        self._broken.add(name)
        self.strip_changed.emit(name)

    def _keep_preview(self, name: str, p: _Picture) -> None:
        """ドラッグしている間は、少し古い結果も見せる(捨てると、手を止めるまで動かない)。古いままにはならない:
        _preview_current が偽なので、続けて今の状態で描き直す"""
        before = self._previews.get(name)
        if p.stamp.session != self._session.number or before and before.stamp.generation > p.stamp.generation:
            return
        self._previews[name] = p
        self._previews.move_to_end(name)
        while len(self._previews) > STRIPS:
            self._drop_preview(next(iter(self._previews)))
        if p.img is not None:
            self._keep_thumb(name, _Picture(p.stamp, _shrink(p.img, THUMB)))
        self.preview_changed.emit(name)

    def _drop_preview(self, name: str) -> None:
        """画面用に変えた画像も捨てる。残すと、開いたコマの分がすべてたまる"""
        del self._previews[name]
        self._pixmaps.pop(("preview", name), None)

    def _keep_thumb(self, name: str, p: _Picture) -> None:
        if self._session.is_current(p.stamp):
            self._thumbs[name] = p
            self.thumb_changed.emit(name)

    # ------------------------------------------------------------ 渡す

    def is_photo(self, name: str) -> bool:
        """帯ではなく、元の写真を見せるコマ(枠を自動で決められなかった)"""
        frame, a = self._session.frame(name), self._session.analysis(name)
        if self._session.by_quad:  # 四隅を指定すれば、枠ができる
            return a is not None and self._session.box(name) is None
        return frame.auto.box is None if frame else a is not None and a.map is None

    def wants_photo(self, name: str) -> bool:
        """四隅を指定する画面を見せるコマ"""
        return self.is_photo(name) or self.corners and name == self._current and self._session.by_quad

    def strip(self, name: str) -> DisplayStrip | None:
        """今の枠の座標の帯。送り穴のないフィルムでは、四角形が変わると使えなくなる"""
        d, a = self._strips.get(name), self._session.analysis(name)
        return d if d is not None and a is not None and d.map is a.map else None

    def photo(self, name: str) -> np.ndarray | None:
        return self._photos.get(name)

    def is_broken(self, name: str) -> bool:
        """帯、元の写真、仕上がりのどれかを作れなかった"""
        p = self._previews.get(name)
        return name in self._broken or p is not None and p.img is None

    def tone(self, name: str) -> ToneParams | None:
        """今の枠での、自動の階調。まだ求めていなければ None"""
        known = self._tones.get(name)
        return known[1] if known and known[0] == self._session.box(name) else None

    def is_thin(self, name: str) -> bool:
        """濃度の範囲が下限を下回った、とても薄いコマ"""
        p = self.tone(name)
        return p is not None and p.hi - p.lo <= C.D_RANGE_MIN + 1e-6

    def preview(self, name: str) -> QPixmap | None:
        """仕上がり。まだなければサムネイル(拡大して見せる)"""
        p = self._previews.get(name)
        return self._pixmap("preview", name, p) if p and p.img is not None else self.thumb(name)

    def thumb(self, name: str) -> QPixmap | None:
        p = self._thumbs.get(name)
        return self._pixmap("thumb", name, p) if p and p.img is not None else None

    def _pixmap(self, kind: str, name: str, p: _Picture) -> QPixmap:
        s = self._session
        mirror, turns = s.roll_settings.mirror, s.turns(name)
        if self.is_photo(name) and s.settings(name).quad_px is None:
            mirror, turns = False, 0  # 切り出していない、元の写真
        key = (p, mirror, turns)
        known = self._pixmaps.get((kind, name))
        if known is None or known[0] != key:
            known = self._pixmaps[kind, name] = key, QPixmap.fromImage(to_image(finish(p.img, mirror, turns)))
        return known[1]

    def _preview_current(self, name: str) -> bool:
        p = self._previews.get(name)
        return p is not None and p.size == self._size and self._session.is_current(p.stamp)

    def _prepared(self, name: str) -> bool:
        """先読みが済んだ。作れなかったコマも含む(含めないと、読めない写真を際限なく読み直す)。開けば、もう一度試す"""
        return self._preview_current(name) and (self.strip(name) is not None or self._previews[name].img is None)

    def _thumb_current(self, name: str) -> bool:
        p = self._thumbs.get(name)
        return p is not None and p.stamp is not None and self._session.is_current(p.stamp)
