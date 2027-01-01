"""画面の部品と RollSession の仲立ち(GUI設計書6章)。

操作はすべてここを通す。状態を変えたら、要る計算を裏に頼み、frames_changed で知らせる。画面の部品は、
知らせを受けて view() などを読み直す。ここが持つのは、開いているコマと絞り込みなど、保存しない表示の状態だけ。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import Enum, auto
from itertools import chain
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from ..app.batch import ContactSheet, ExportJob, ExportResult, Workers
from ..app.roll_session import Category, DecideJob, RollSession, SettleJob, Settled
from ..core.exceptions import FilmScanError, SettingsSaveError
from ..core.models import FrameAnalysis, FrameBox, FrameDecision, RollSettings, ToneSettings
from ..imaging.names import split_name
from ..imaging.pipeline import move_edges
from ..imaging.render import outside_photo, valid_quad
from ..imaging.roll import mixed_film
from ..imaging.lattice import film_to_px
from ..imaging.strip import Rim, cut_size, rim
from . import strings
from .pictures import Pictures
from .workers import Batch, Pool

log = logging.getLogger(__name__)

SAVE_DELAY = 1000  # 最後の変更から保存するまで [ミリ秒]

Key = tuple[str, tuple[float, float]]  # 再判定するコマの名前と位置


class Show(Enum):
    NOTHING = auto()  # 画像を出せない(未解析、読めない写真)
    STRIP = auto()  # まっすぐにしたネガと枠
    PHOTO = auto()  # 元の写真と四隅


@dataclass(frozen=True)
class Spot:
    """枠を動かせる位置"""

    u: float
    box: FrameBox  # そこへ動かしたときの枠。まだ計算していなければ、今の枠をずらしたもの


@dataclass(frozen=True)
class FrameView:
    """開いているコマの、表示に要るもの一式"""

    name: str
    title: str
    show: Show
    category: Category
    label: str
    text: str
    box: FrameBox | None
    spots: tuple[Spot, ...]
    position: float | None  # 枠の中心。None なら、コマの並びに沿っては動かせない
    can_step: bool  # 前後の位置か候補へ動かせる
    can_edit: bool  # 辺を動かせる
    size: tuple[int, int] | None  # 元の写真
    quad: list[tuple[float, float]] | None
    can_set_quad: bool
    by_quad: bool  # 送り穴のないフィルム
    outline: tuple[tuple[float, float], ...]  # 四隅を指定する画面に重ねる、今の枠 [元の写真の px]
    flip: tuple[bool, bool]  # 帯の左右、上下を反転して見せる
    perforation: Rim
    can_rotate: bool
    can_approve: bool
    can_reset: bool
    excluded: bool
    tone: ToneSettings
    auto_gamma: float | None
    info: str


@dataclass(frozen=True)
class Notice:
    text: str
    lasting: bool = False  # 閉じられない


class Controller(QObject):
    session_changed = Signal()  # フォルダを開いた、または解析し直す
    frames_changed = Signal()  # 区分、枠、設定、開いているコマのどれかが変わった
    progress_changed = Signal()  # 解析の進み具合
    restored = Signal(list)  # 元に戻した、またはやり直したコマ
    message = Signal(str)  # ステータスバーに出す
    error = Signal(str)  # メッセージボックスで出す

    def __init__(self, workers: Callable[[], Workers] = Workers, parent: QObject | None = None):
        """workers: 子プロセスの組を作る関数。テストで差し替える"""
        super().__init__(parent)
        self.session: RollSession | None = None
        self.current: str | None = None
        self.filter: Category | None = None
        self.stopping = False  # 解析の中止を頼んだ
        self.exporting = False
        self.pictures = Pictures(self)
        self._workers = workers
        self._decisions = Pool(2, self)
        self._batch = Batch(self)
        self._asked: set[Key] = set()  # 計算している再判定
        self._failed: set[Key] = set()  # 計算に失敗した候補。コマを開き直すまで、頼み直さない
        self._gesture: object = None  # 辺を動かしているドラッグ
        self._edge_from = 0.0  # そのドラッグを始めたときの、辺の調整
        self._closed_notices: set[str] = set()
        self._save_timer = QTimer(self, singleShot=True, interval=SAVE_DELAY)
        self._save_timer.timeout.connect(self._autosave)

    # ------------------------------------------------------------ フォルダと解析

    def open_folder(self, folder: Path) -> bool:
        """フォルダを開き、解析を始める。前のフォルダの設定は、先に save で保存しておくこと"""
        try:
            session = RollSession(folder)
        except OSError as ex:
            log.error("フォルダを開けない: %s", ex)
            self.error.emit(f"フォルダを開けませんでした。\n{folder}\n\n{ex.strerror or ex}")
            return False
        self._leave()
        self.session = session
        self.current = None
        self._closed_notices.clear()
        self._enter()
        return True

    def reanalyze(self) -> None:
        """設定を残し、すべて解析し直す"""
        if self.session is None or self.exporting:
            return
        try:
            self.session.reanalyze()
        except OSError as ex:
            log.error("解析し直せない: %s", ex)
            self.error.emit(f"フォルダを開けませんでした。\n{self.session.folder}\n\n{ex.strerror or ex}")
            return
        self._closed_notices.clear()
        self._enter()

    def _leave(self) -> None:
        self._batch.cancel()
        self._save_timer.stop()
        if self.session is not None:
            self.session.close()

    def _enter(self, start: bool = True) -> None:
        self.filter = None
        self._asked, self._failed = set(), set()  # 前のものは、まだ計算しているものが持っている
        self.pictures.reset(self.session)
        if self.current is not None and self.current not in (names := self.session.names):
            photo = split_name(self.current)[0]  # ハーフ判の2コマ目からは、解析が終わるまでなくなる。同じ写真を開いておく
            self.current = next((n for n in names if split_name(n)[0] == photo), None)
        if self.current is not None:
            self.pictures.open(self.current)
        self.session_changed.emit()
        if self.session.photos and start:
            self.start_analysis()
        else:
            self._batch.cancel()
            self._after()

    def start_analysis(self) -> None:
        """解析を始める、または中止した解析を再開する"""
        s = self.session
        if s.analyzing or self.exporting or not s.not_analyzed:
            return
        self.stopping = False
        number, paths, fmt = s.number, s.start_analysis(), s.format

        def work(cancel: threading.Event) -> Iterator[FrameAnalysis]:
            with self._workers() as w:
                yield from w.analyze(paths, cancel, fmt)

        def item(a: FrameAnalysis) -> None:
            if self.session is s and s.add_analysis(number, a):
                self.pictures.add_rough(a)
                self.pictures.refresh()
                self.progress_changed.emit()
                self.frames_changed.emit()

        def done(error: Exception | None) -> None:
            if self.session is not s or s.number != number:
                return
            if error is not None:
                self.error.emit(_reason(error))
            job = s.settle_job(self._workers)
            self._decisions.submit(job.run, lambda result, ex: self._settled(s, job, result, ex))

        self._batch.start(work, item, done)
        self.progress_changed.emit()
        self._after()

    def _settled(self, s: RollSession, job: SettleJob, result: Settled | None, error: Exception | None) -> None:
        if self.session is not s:
            return
        if error is not None:
            if job.session == s.number:  # 「解析しています」のまま止まらないように、始める前に戻す
                s.discard_analysis()
                self._enter(start=False)
                self.error.emit(f"{_reason(error)}。\n「解析を再開」を押すと、もう一度解析します。")
            return
        if not s.finish_analysis(job, result):
            return
        self.stopping = False
        self.progress_changed.emit()
        self._failed.clear()
        self._after()
        n, left = s.counts()[Category.REVIEW], len(s.not_analyzed)
        self.message.emit((f"解析を中止しました。残りは {left}枚です。" if left else "解析が終わりました。")
                          + (f"要確認が {n}コマあります。" if n else "要確認のコマはありません。"))

    def stop_analysis(self) -> None:
        if self.session is not None and self.session.analyzing:
            self.stopping = True
            self._batch.cancel()
            self.progress_changed.emit()

    @property
    def progress(self) -> tuple[int, int]:
        """(解析が終わった写真, 全部)"""
        total = len(self.session.photos)
        return total - len(self.session.not_analyzed), total

    @property
    def deciding(self) -> bool:
        """全部の写真を読み終え、枠を決めている。135ではすぐ終わるが、送り穴のないフィルムでは数秒以上かかる。中止はできない"""
        done, total = self.progress
        return self.session.analyzing and self.session.by_quad and done == total

    def shutdown(self) -> None:
        """裏の計算を止める。設定は保存しない"""
        self._save_timer.stop()
        if self.session is not None:
            self.session.close()  # 先に閉じると、動いている判定が、残りのコマを計算せずに終わる
        self._batch.close()
        self._decisions.close()
        self.pictures.close()

    # ------------------------------------------------------------ 再判定

    def _ask(self) -> None:
        """足りない再判定を頼む。スレッドの数だけにして、空くたびにその時の状態から選び直す。

        まとめて頼むと、コマを続けて送ったときに古い計算がたまり、今のコマの順番がなかなか来ない
        """
        while len(self._asked) < self._decisions.threads and (job := self._next_job()):
            self._start(job)

    def _next_job(self) -> DecideJob | None:
        """今の位置の判定を待っているコマ(開いているコマが先)、続けて、開いているコマの候補"""
        s, name = self.session, self.current
        waiting = sorted(s.pending_jobs(), key=lambda j: j.analysis.frame_id != name)
        ahead = (j for j in (s.jobs(name) if name is not None else ()) if _key(j) not in self._failed)
        return next((j for j in chain(waiting, ahead) if _key(j) not in self._asked), None)

    def _start(self, job: DecideJob) -> None:
        s, asked, key = self.session, self._asked, _key(job)
        asked.add(key)

        def done(d: FrameDecision | None, _: Exception | None) -> None:
            if asked is not self._asked:  # 別のフォルダを開いた、または解析し直した
                return
            asked.discard(key)
            if not s.finish_decision(job, d):  # 解析を再開して、ロール値が変わった
                self._ask()
                return
            if d is None:
                self._failed.add(key)
            self._after()

        self._decisions.submit(job.run, done)

    # ------------------------------------------------------------ 状態を変えた後

    def _after(self) -> None:
        s = self.session
        self._ask()
        if s.needs_save and not self._save_timer.isActive():
            self._save_timer.start()
        self.pictures.refresh()
        self.frames_changed.emit()

    def _did(self, changed: bool) -> bool:
        if changed:
            self._save_timer.stop()  # 最後の変更から数える
            self._after()
        return changed

    def _autosave(self) -> None:
        if error := self.save():
            self.message.emit(f"{error}。次に変更したときに、もう一度保存します。")

    def save(self) -> str | None:
        """変更があれば保存する。できなければ、理由を返す"""
        self._save_timer.stop()
        if self.session is None:
            return None
        try:
            self.session.save()
        except SettingsSaveError as ex:
            log.error("設定を保存できない: %s", ex)
            return ex.user_message
        return None

    # ------------------------------------------------------------ 開くコマ

    def open(self, name: str) -> None:
        s = self.session
        if self.filter is not None and s.category(name) is not self.filter:
            self.filter = None
        if name != self.current:
            self.current = name
            self.pictures.corners = False
            self._failed.clear()
            self._ask()
        self.pictures.open(name)
        self.frames_changed.emit()

    def open_any(self) -> None:
        """1コマずつの画面に移ったときに、何か1つ開いておく"""
        if self.current is None and self.session is not None and self.session.names:
            self.open(self.session.names[0])

    def set_filter(self, category: Category | None) -> None:
        """絞り込み。開いているコマが合わなければ、合う最初のコマへ移る。合うコマがなければ、絞り込まない"""
        s = self.session
        self.filter = category
        if category is not None and (self.current is None or s.category(self.current) is not category):
            first = next((n for n in s.names if s.category(n) is category), None)
            if first is not None:
                self.open(first)
                return
            self.filter = None
        self.frames_changed.emit()

    def listed(self) -> list[str]:
        """一覧に出すコマ。開いているコマは、絞り込みに合わなくなっても、ほかへ移るまで残す"""
        s = self.session
        return [n for n in s.names if self.filter is None or n == self.current or s.category(n) is self.filter]

    # ------------------------------------------------------------ 枠の操作。どれも、開いているコマに効く

    def move(self, u: float, gesture: object = None) -> bool:
        return self._did(self.session.move(self.current, u, gesture))

    def step(self, direction: int) -> bool:
        """画面で見た右(+1)か左(−1)の、隣の位置へ"""
        name = self.current
        if name is None or not self.session.can_step(name):
            return False
        if self.session.by_quad:
            if not (done := self._did(self.session.step(name, direction))):
                self.message.emit("この先に、ほかの候補はありません。" if direction > 0 else "自動で選んだ枠です。この前に候補はありません。")
            return done
        flipped, _ = self._flip(name)
        if self._did(self.session.step(name, -direction if flipped else direction)):
            return True
        self.message.emit("この先に、動かせる位置はありません。")
        return False

    def move_edge(self, side: str, mm: float, gesture: object) -> bool:
        """辺を、ドラッグを始めた位置から mm 動かす"""
        if gesture is not self._gesture:
            self._gesture = gesture
            self._edge_from = self.session.settings(self.current).edge_offset_mm.get(side, 0.0)
        return self._did(self.session.set_edge(self.current, side, self._edge_from + mm, gesture))

    def set_corners(self, on: bool) -> None:
        """四隅を指定する画面と、仕上がりの画面を切り替える。送り穴のないフィルムだけ"""
        if self.session is not None and self.session.by_quad and self.current is not None:
            self.pictures.corners = on
            self.pictures.refresh()
            self.frames_changed.emit()

    def set_quad(self, quad: Sequence[tuple[float, float]], gesture: object = None) -> bool:
        self.pictures.corners = self.session.by_quad  # 枠ができても、四隅を指定する画面のままにする
        return self._did(self.session.set_quad(self.current, quad, gesture))

    def reset(self) -> bool:
        return self._did(self.session.reset(self.current))

    def approve(self) -> bool:
        """この枠で確定し、次のコマへ移る。絞り込んでいれば、その中の次へ"""
        s, name = self.session, self.current
        if name is None:
            return False
        if not s.approve(name):
            if s.ready and not s.is_pending(name) and s.category(name) in (Category.AUTO, Category.APPROVED):
                self.message.emit("このコマは、確定しなくても書き出せます。")
            return False
        wanted = self.filter or Category.REVIEW
        names = s.names
        i = names.index(name)
        rest = [n for n in names[i + 1:] + names[:i] if s.category(n) is wanted]
        label = strings.LABELS[wanted]
        self.message.emit(f"{self.title(name)} を確定しました。"
                          + (f"残りの{label}は {len(rest)}コマです。" if rest else f"{label}のコマは、もうありません。"))
        if rest:
            self._did(True)
            self.open(rest[0])
        else:
            self.filter = None
            self._did(True)
        return True

    # ------------------------------------------------------------ ほかの操作

    def rotate(self, names: Sequence[str], quarters: int) -> bool:
        """反時計回りに90度 × quarters"""
        if self.session is None or not self.session.ready:
            return False
        if not names:
            self.message.emit("回転するコマを選んでください。")
            return False
        return self._did(self.session.rotate(names, quarters))

    def rotate_rest(self) -> bool:
        s, name = self.session, self.current
        names = s.names
        n = len(names) - names.index(name) - 1
        if not self._did(s.rotate_rest(name)):
            self.message.emit("以降のコマは、もう同じ向きです。" if n else "これより後ろのコマはありません。")
            return False
        self.message.emit(f"{self.title(name)} より後ろの {n}コマを、同じ向きにしました。{strings.CTRL}Z で戻せます。")
        return True

    def set_tone(self, gesture: object, **changes: float | None) -> bool:
        tone = replace(self.session.settings(self.current).tone, **changes)
        return self._did(self.session.set_tone([self.current], tone, gesture))

    def reset_tone(self) -> bool:
        return self._did(self.session.set_tone([self.current], ToneSettings()))

    def tone_to_all(self) -> bool:
        if not self._did(self.session.tone_to_all(self.current)):
            return False
        self.message.emit(f"明るさの設定を、すべてのコマに当てはめました。{strings.CTRL}Z で戻せます。")
        return True

    def set_exclude(self, names: Sequence[str], exclude: bool) -> bool:
        return self._did(self.session.set_exclude(names, exclude))

    def set_mirror(self, on: bool) -> bool:
        return self._did(self.session.set_roll(mirror=on))

    def set_perforation(self, on: bool) -> bool:
        if not self._did(self.session.set_roll(include_perforation=on)):
            return False
        self.message.emit(f"{len(self.session.names)}コマすべてを、"
                          + (("フィルムの縁まで" if self.session.by_quad else "パーフォレーションまで") + "含めて切り出します。" if on
                             else "画像の部分だけ切り出します。"))
        return True

    def set_format(self, name: str) -> bool:
        """コマの大きさ(判型)。コマの分け方が変わるので、解析し直す"""
        if self.exporting or not self.session.set_roll(film_format=name):
            return False
        self._closed_notices.clear()
        self._enter()
        return True

    def set_output(self, **changes) -> bool:
        """書き出しの設定。選べない値なら ValueError"""
        return self._did(self.session.set_roll(**changes))

    def undo(self) -> None:
        self._restored(self.session.undo() if self.session else [])

    def redo(self) -> None:
        self._restored(self.session.redo() if self.session else [])

    def _restored(self, names: list[str]) -> None:
        if names:
            self._failed.clear()
            self._did(True)
            self.restored.emit(names)

    # ------------------------------------------------------------ 書き出し

    def export(self, jobs: Sequence[ExportJob], item: Callable[[ExportResult], None],
               done: Callable[[Exception | None], None], sheet: ContactSheet | None = None) -> None:
        settings: RollSettings = self.session.roll_settings
        self.exporting = True

        def work(cancel: threading.Event) -> Iterator[ExportResult]:
            with self._workers() as w:
                results = w.export(jobs, settings, cancel)
                yield from sheet.collect(results, cancel) if sheet else results

        def finished(error: Exception | None) -> None:
            self.exporting = False
            done(error)

        self._batch.start(work, item, finished)

    def stop_export(self) -> None:
        if self.exporting:
            self._batch.cancel()

    # ------------------------------------------------------------ 表示するもの

    def title(self, name: str) -> str:
        return strings.title(name, self.session.names)

    def label(self, name: str) -> str:
        """区分の文言"""
        s = self.session
        category = s.category(name)
        if category is Category.REVIEW and s.box(name) is None and not s.is_pending(name):
            return strings.NO_BOX
        return strings.LABELS[category]

    def _flip(self, name: str) -> tuple[bool, bool]:
        """帯を仕上がりの向きに合わせる。90度の回転には合わせない(GUI設計書5.2)"""
        half = self.session.turns(name) == 2
        return self.session.roll_settings.mirror != half, half

    def view(self) -> FrameView | None:
        """開いているコマ"""
        name, s = self.current, self.session
        if s is None or name is None:
            return None
        a, frame, box, settings = s.analysis(name), s.frame(name), s.box(name), s.settings(name)
        if a is None or a.size is None:
            show = Show.NOTHING
        else:
            show = Show.PHOTO if self.pictures.wants_photo(name) else Show.STRIP
        here, perforation = s.position(name), rim(a, s.roll_settings.include_perforation)
        spots = ()
        if here is not None and box is not None:
            spots = tuple(Spot(u, s.box_at(name, u) or move_edges(box, dict.fromkeys("LR", u - here)))
                          for u in s.candidates(name))
        black = ""
        if box is not None:
            if outside_photo(a, box, False):
                black = strings.BLACK_PHOTO
            elif perforation and outside_photo(a, box, True):
                black = strings.BLACK_FILM
        category, tone = s.category(name), self.pictures.tone(name)
        pending = s.is_pending(name)
        moved = s.is_moved(name)
        quad, outline = settings.quad_px, ()
        if s.by_quad and box is not None and show is Show.PHOTO:
            quad = quad or list(a.place.quad_px)
            outline = tuple(map(tuple, film_to_px(a.map, _around(box))))
        text = strings.explain(category, frame, moved=moved, pending=pending, thin=self.pictures.is_thin(name), black=black)
        if show is Show.PHOTO and settings.quad_px is not None and not valid_quad(settings.quad_px):
            text = strings.TWISTED
        return FrameView(
            name=name, title=self.title(name), show=show, category=category, label=self.label(name), text=text,
            box=box, spots=spots, position=here, can_step=s.can_step(name), can_edit=s.can_edit(name),
            size=a and a.size, quad=quad, can_set_quad=s.ready and show is Show.PHOTO,
            by_quad=s.by_quad, outline=outline,
            flip=self._flip(name), perforation=perforation, can_rotate=frame is not None,
            can_approve=s.ready and s.can_approve(name),
            can_reset=frame is not None and (moved or settings.approved or show is Show.PHOTO and settings.quad_px is not None),
            excluded=settings.exclude, tone=settings.tone, auto_gamma=tone and tone.gamma,
            info=_info(a, box, perforation),
        )

    def notices(self) -> list[Notice]:
        """上部に出す知らせ。lasting でないものは、閉じるとそのフォルダでは出さない"""
        s = self.session
        if s is None:
            return []
        found = []
        kept = "、".join(p.name for p in s.settings_kept)
        if s.settings_too_new:
            found.append(Notice("新しい版で作られた設定のため、読み込めませんでした。変更は保存されません。", True))
        elif not s.can_save:
            found.append(Notice(f"保存されていた設定を読み込めませんでした({kept})。変更は保存されません。", True))
        elif kept:
            found.append(Notice(f"保存されていた設定を読み込めませんでした。元のファイルは {kept} として残してあります。"))
        if s.by_quad:
            found.append(Notice(strings.UNPROVEN))
        if s.ready:
            if s.by_quad:
                if not s.roll and len(s.names) > 1:
                    found.append(Notice(strings.NO_GROUP))
            elif mixed_film(s.roll):
                names = strings.some([self.title(n) for n in s.roll.mixed])
                found.append(Notice("別のフィルムが混ざっている可能性があります" + (f": {names}" if names else "。")))
            elif s.roll.phi is None and any(s.box(n) for n in s.names):
                found.append(Notice("ロールの基準を求められませんでした。枠の位置を1コマずつ確かめてください。"))
            if s.replaced:
                found.append(Notice(f"前回と違う写真です。向きと枠を確かめてください: {self._some(s.replaced)}"))
            if s.unapproved:
                found.append(Notice(f"枠の位置が変わったので、確定を外しました: {self._some(s.unapproved)}"))
        return [n for n in found if n.lasting or n.text not in self._closed_notices]

    def close_notices(self) -> None:
        self._closed_notices |= {n.text for n in self.notices()}
        self.frames_changed.emit()

    def _some(self, names: Sequence[str]) -> str:
        return strings.some([self.title(n) for n in names])


def _key(job: DecideJob) -> Key:
    return job.analysis.frame_id, job.center


def _reason(error: Exception) -> str:
    return error.user_message if isinstance(error, FilmScanError) else FilmScanError.user_message


def _around(b: FrameBox) -> np.ndarray:
    """枠に沿って1周する点 (u, v)"""
    t = np.linspace(-1, 1, 15)
    u = (b.left.pos + b.right.pos + t * (b.right.pos - b.left.pos)) / 2
    v = (b.top.pos + b.bottom.pos + t * (b.bottom.pos - b.top.pos)) / 2
    return np.concatenate([np.stack([u, b.top.at(t)], 1), np.stack([b.right.at(t), v], 1),
                           np.stack([u, b.bottom.at(t)], 1)[::-1], np.stack([b.left.at(t), v], 1)[::-1]])


def _info(a: FrameAnalysis | None, box: FrameBox | None, perforation: Rim) -> str:
    """切り出す大きさと、送り穴の数"""
    if box is None or a is None:
        return ""
    width, height = cut_size(box, perforation)
    if a.place is not None:
        return f"切り出し 約{width * a.place.mm:.0f} × {height * a.place.mm:.0f} mm\n縦横比 {max(width / height, height / width):.3f}"
    if a.lattice is None:
        return ""
    return f"切り出し {width:.2f} × {height:.2f} mm\n送り穴 {a.lattice.n_holes}個　ずれ {a.lattice.rms_mm:.3f} mm"
