"""開いているフォルダ(1本のロール)の状態(GUI設計書4章、6.2)。

RollSession はメインスレッドだけが触る。裏のスレッドで行う計算は Job として渡し、run() の結果を finish_* で受け取る。
設定(FrameSettings、RollSettings)は書き換えず、変えるたびに新しいものに置き換えるので、渡した後で変わることはない。

操作の関数は、変わったかどうかを返す。今はできない操作なら、何もせず False を返す。
"""

from __future__ import annotations

import itertools
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np

from ..core.exceptions import FilmScanError
from ..core.models import (
    Confidence,
    FrameAnalysis,
    FrameBox,
    FrameDecision,
    FrameFormat,
    FrameSettings,
    RollSettings,
    RollValues,
    ToneSettings,
)
from ..imaging import constants as C
from ..imaging.lattice import film_to_px, px_to_film
from ..imaging.loader import list_images
from ..imaging.names import frame_name, split_name
from ..imaging.pipeline import candidates, decide, doubt_overlaps, move_edges
from ..imaging.quad_pipeline import compute_groups, placed
from ..imaging.quad_roll import Group
from ..imaging.render import auto_turns, valid_quad
from ..imaging.roll import compute_roll
from .batch import ExportPlan, Frame, Workers, decide_quad, output_folder, plan_export, total_turns
from .sidecar import BLACK, EDGE_MM, GAMMA, WHITE, Item, Sidecar, Source, check_roll
from .strips import StripStore
from .undo import History, Values

log = logging.getLogger(__name__)

MOVED_MM = 0.3  # 確定したコマの辺がこれ以上動いたら、確定を外す(本体編8.1)

_AUTO = FrameSettings()
_BROKEN = FrameDecision(None, Confidence.FAILED, (FilmScanError.user_message,))  # 判定の計算そのものが失敗した
_UNAPPROVE = {"approved": False, "approved_edges_px": None}
_IMAGE = {"center_px", "edge_offset_mm", "quad_px", "tone"}  # 変わると、仕上がりを描き直す項目
_ANYTIME = {"tone", "exclude"}  # 解析中でも変えられる項目
_numbers = itertools.count(1)

Center = tuple[float, float]
Corners = tuple[Center, ...]
Place = Center | Corners  # 手で指定した枠の位置。送り穴のないフィルムでは、四隅
Roll = RollValues | tuple[Group, ...]  # フォルダで共通の値。送り穴のないフィルムでは、縦横比の組


class Category(str, Enum):
    """画面に出す区分(GUI設計書4.1)。保存せず、毎回求める"""

    ANALYZING = "analyzing"
    NOT_ANALYZED = "not_analyzed"
    EXCLUDED = "excluded"
    APPROVED = "approved"
    REVIEW = "review"
    MANUAL = "manual"
    ESTIMATED = "estimated"
    AUTO = "auto"


# ---------------------------------------------------------------- 裏で行う計算


@dataclass(frozen=True)
class Stamp:
    """計算を頼んだときの番号。結果が戻ったときに RollSession.is_current で調べ、違えば捨てる"""

    session: int
    name: str
    generation: int


@dataclass(frozen=True)
class Settled:
    roll: Roll
    auto: dict[str, FrameDecision]
    placed: dict[str, dict[Place, FrameDecision]]


@dataclass(frozen=True, eq=False)
class SettleJob:
    """ロール値と、全コマの最終決定"""

    session: int
    turn: int
    analyses: tuple[FrameAnalysis, ...]
    centers: dict[str, Place]
    strips: StripStore
    workers: Callable[[], Workers] | None = None  # 子プロセスの組を作る関数。送り穴のないフィルムの判定に使う。None=使わない
    cancel: Event | None = None  # 立てると、送り穴のないフィルムの、残りの判定をやめる。結果は使えない

    def run(self) -> Settled:
        if any(a.format and a.format.film for a in self.analyses):
            return self._run_quads()
        roll = compute_roll(self.analyses)
        auto, placed = {}, {}
        for a in self.analyses:
            name = a.frame_id
            auto[name] = _decide(self.strips, a, roll, None) or _BROKEN
            if name in self.centers and (d := _decide(self.strips, a, roll, self.centers[name])):
                placed[name] = {self.centers[name]: d}
        return Settled(roll, doubt_overlaps(self.analyses, auto), placed)

    def _run_quads(self) -> Settled:
        known = compute_groups(self.analyses)
        auto = dict.fromkeys((a.frame_id for a in self.analyses), _BROKEN)
        if self.workers is None:
            found = ((a.frame_id, _decide(self.strips, a, known, None)) for a in self.analyses)
            auto |= {name: d for name, d in found if d}
        elif not self.strips.closed:
            # フォルダを閉じるか、中止したら、残りをやめる
            stop = SimpleNamespace(is_set=lambda: self.strips.closed or self.cancel is not None and self.cancel.is_set())
            with self.workers() as w:
                auto |= {name: d for name, d in w.decide(self.analyses, self.strips, known, stop) if d}
        made = {a.frame_id: {at: d} for a in self.analyses
                if (at := self.centers.get(a.frame_id)) and (d := _decide(self.strips, a, known, at))}
        return Settled(known, auto, made)


@dataclass(frozen=True, eq=False)
class DecideJob:
    """1コマの、手動の位置 center での再判定。ほかの設定には左右されない"""

    session: int
    roll: Roll
    analysis: FrameAnalysis
    center: Place
    strips: StripStore

    def run(self) -> FrameDecision | None:
        return _decide(self.strips, self.analysis, self.roll, self.center)


def _decide(strips: StripStore, a: FrameAnalysis, roll: Roll, center: Place | None) -> FrameDecision | None:
    """計算に失敗したら None。メモリ不足など一時的なことがあるので、判定の結果(FAILED)とは区別する。

    フォルダを閉じた後も None。結果は使われないので、残りのコマに時間をかけない
    """
    if strips.closed:
        return None
    if a.format and a.format.film:
        return decide_quad(a, strips, roll, center)
    try:
        return decide(strips.load(a), roll, FrameSettings(center_px=center))
    except Exception:  # 1コマの失敗で、ほかのコマの処理を止めない
        if strips.closed:
            log.info("%s フォルダを閉じたので、判定をやめた", a.frame_id)
        else:
            log.exception("%s 判定に失敗", a.frame_id)
        return None


# ---------------------------------------------------------------- 状態


@dataclass(eq=False)
class _State:
    path: Path
    saved_as: str  # 設定ファイルでの名前
    settings: FrameSettings = field(default_factory=FrameSettings)
    source: Source | None = None
    analysis: FrameAnalysis | None = None
    auto: FrameDecision | None = None  # 手動の指定を除いた判定
    placed: dict[Place, FrameDecision] = field(default_factory=dict)  # 手動の位置ごとの判定。辺の調整は含まない
    decision: FrameDecision | None = None  # 手動の指定を反映した判定。再判定が終わるまでは、前のもの
    pending: bool = False  # 再判定を待っている
    generation: int = 0

    @property
    def shown(self) -> FrameAnalysis | None:
        """今の枠の座標に合わせた解析結果"""
        return self.analysis and placed(self.analysis, self.decision)

    @property
    def place(self) -> Place | None:
        """手で指定した枠の位置"""
        if self.analysis is None or not (self.analysis.format and self.analysis.format.film):
            return self.settings.center_px
        return _corners(self.settings.quad_px)


class RollSession:
    def __init__(self, folder: Path):
        """フォルダを開く。解析は start_analysis から"""
        self.folder = Path(folder)
        self.number = next(_numbers)
        self.photos = list_images(self.folder)
        self.roll: Roll | None = None
        self.analyzing = False
        self.replaced: list[str] = []  # 前回と違う写真(本体編8.1の source)
        self.unapproved: list[str] = []  # 枠が動いたので、確定を外したコマ
        self._collecting = False  # 第1パスの結果を受け取る
        self._turn = 0  # 解析を始めた回数。中止して再開したとき、前の回のロール値を受け取らないため
        self._history = History()
        self._sidecar = Sidecar(self.folder)
        loaded = self._sidecar.load()
        self.can_save = loaded.can_save
        self.settings_too_new = loaded.too_new
        self.settings_kept = loaded.kept  # 読めなかったので残した設定のファイル
        self._dirty = loaded.move
        self.roll_settings = loaded.roll
        try:
            output_folder(self.folder, loaded.roll)
        except ValueError:  # 設定ごと写したフォルダを開いた、など。残すと、書き出しの画面で保存先を直すこともできない
            log.warning("書き出し先が写真のフォルダなので、既定の場所に戻す: %s", self.folder)
            self.roll_settings = replace(loaded.roll, output_dir=None)
        self._absent = dict(loaded.items)  # フォルダにない写真の設定。消さずに残す
        self._frames: dict[str, _State] = {}
        self._take_photos()
        self._strips = self._new_strips()

    @property
    def format(self) -> FrameFormat:
        return C.FORMATS[self.roll_settings.film_format]

    @property
    def by_quad(self) -> bool:
        """送り穴のないフィルム。枠は四隅で決まり、コマの並びに沿って動かすことはできない"""
        return self.format.film is not None

    def _new_strips(self) -> StripStore:
        return StripStore(len(self.photos) * (1 if self.format == C.FULL else 2))

    def _take_photos(self) -> None:
        """写真1枚に1コマを用意する。ハーフ判で写っているコマの数は、解析するまで分からないので、後で足す(_add_frame)"""
        for f in self._frames.values():
            if f.settings != _AUTO:
                self._absent[f.saved_as] = Item(f.settings, f.source)
        self._frames = {}
        for p in self.photos:
            name = p.name if self.format.single else frame_name(p.name, 1)
            self._frames[name] = self._new_state(name, p)

    def _new_state(self, name: str, path: Path) -> _State:
        saved_as = f"{name}|{self.format.name}" if self.by_quad else name  # 枠の座標が違うので、通常サイズの設定と混ぜない
        item = self._absent.pop(saved_as, None)
        return _State(path, saved_as, item.settings, item.source) if item else _State(path, saved_as)

    def _add_frame(self, name: str) -> None:
        """同じ写真の、1つ前の番号のコマの後ろに足す"""
        photo, number = split_name(name)
        before = frame_name(photo, number - 1)
        frames = {}
        for n, f in self._frames.items():
            frames[n] = f
            if n == before:
                frames[name] = self._new_state(name, f.path)
        self._frames = frames

    def close(self) -> None:
        """一時ファイルを消す。設定は保存しない"""
        self._strips.close()

    # ------------------------------------------------------------ 解析

    def reanalyze(self) -> None:
        """すべて解析し直す準備。フォルダの写真も調べ直す。設定は残し、履歴は消す"""
        self.photos = list_images(self.folder)
        self.replaced, self.unapproved = [], []
        self.discard_analysis()

    def discard_analysis(self) -> None:
        """解析の結果を捨て、始める前に戻す。設定は残し、履歴は消す。

        ロール値の計算に失敗したときにも使う。フォルダを読めなくても戻れるように、写真は調べ直さない。設定はもう
        外してあり、解析し直しても見つからないので、確かめてもらうコマ(replaced、unapproved)は残す
        """
        self._strips.close()
        self.number = next(_numbers)
        self.roll = None
        self.analyzing = self._collecting = False
        self._history.clear()
        self._take_photos()
        self._strips = self._new_strips()

    def start_analysis(self) -> list[Path]:
        """解析を始める、または中止した解析を再開する。まだ解析していない写真を返す"""
        self.analyzing = self._collecting = True
        self._turn += 1
        return [f.path for f in self._frames.values() if f.analysis is None]

    def add_analysis(self, session: int, a: FrameAnalysis) -> bool:
        """第1パスの結果を1つ受け取る。settle_job の後に届いたものは受け取らず、未解析のまま残す"""
        if session != self.number or not self._collecting:
            return False
        if a.frame_id not in self._frames:
            self._add_frame(a.frame_id)
        if self._frames[a.frame_id].analysis is not None:
            return False
        f = self._frames[a.frame_id]
        self._check_source(f, a)
        f.analysis = self._strips.put(a)
        f.generation += 1
        return True

    def _check_source(self, f: _State, a: FrameAnalysis) -> None:
        """設定を決めたときと写真が違えば、使えない設定を外す(本体編8.1)"""
        if a.size is None:  # 読めなかった。次に読めたときに比べる
            return
        try:
            now = Source(f.path.stat().st_size, a.size)
        except OSError as ex:
            log.warning("%s 大きさを調べられない: %s", a.frame_id, ex)
            return
        before, f.source = f.source, now
        if before is None or before == now or f.settings == _AUTO:
            return
        lost = dict(_UNAPPROVE)
        if before.size != now.size:  # 元画像の座標が使えない
            lost |= {"center_px": None, "edge_offset_mm": {}, "quad_px": None}
        f.settings = replace(f.settings, **lost)
        if a.frame_id not in self.replaced:
            self.replaced.append(a.frame_id)
        self._dirty = True
        log.warning("%s 前回と違う写真: %s → %s", a.frame_id, before, now)

    def settle_job(self, workers: Callable[[], Workers] | None = None) -> SettleJob:
        """解析が終わった(中止した)ときに行う計算。中止したら、終わったコマだけで求める。

        中止しても、処理中だったコマの結果は届く。Workers.analyze を最後まで受け取ってから呼ぶこと。
        workers は、時間のかかる判定を任せる子プロセスの組を作る関数
        """
        self._collecting = False
        done = {n: f for n, f in self._frames.items() if f.analysis is not None}
        centers = {n: f.place for n, f in done.items() if f.place is not None}
        return SettleJob(self.number, self._turn, tuple(f.analysis for f in done.values()), centers, self._strips, workers)

    def finish_analysis(self, job: SettleJob, result: Settled) -> bool:
        if job.session != self.number or job.turn != self._turn or not self.analyzing:
            return False
        self.roll = result.roll
        self.analyzing = False
        for name, auto in result.auto.items():
            f = self._frames[name]
            f.auto, f.decision, f.placed = auto, auto, dict(result.placed.get(name, {}))
            f.generation += 1
            self._refresh(name)
        return True

    # ------------------------------------------------------------ 再判定

    def jobs(self, name: str) -> list[DecideJob]:
        """コマを開いたときの計算。今の位置がまだならそれを先に、続けて、まだ判定していない候補を近い順に"""
        f = self._frames[name]
        if self.by_quad:
            if not self.ready or not self._decidable(f):
                return []
            places = [f.place] if f.place is not None and (f.pending or f.decision is _BROKEN) else []
            return [self._job(f, q) for q in dict.fromkeys((*places, *f.auto.others)) if q not in f.placed]
        if not self._movable(f):
            return []
        here = self._position(f)
        near = sorted(self.candidates(name), key=lambda u: abs(u - here))
        centers = [f.settings.center_px] if f.pending or f.decision is _BROKEN else []
        centers += [c for u in near if (c := _center_px(f.analysis, u)) not in centers]
        return [self._job(f, c) for c in centers if c not in f.placed]

    def pending_jobs(self) -> list[DecideJob]:
        """再判定を待っているコマの計算。操作や「元に戻す」の後に頼む"""
        return [self._job(f, f.place) for f in self._frames.values() if f.pending]

    def _job(self, f: _State, center: Place) -> DecideJob:
        return DecideJob(self.number, self.roll, f.analysis, center, self._strips)

    def finish_decision(self, job: DecideJob, d: FrameDecision | None) -> bool:
        """位置ごとに覚えるので、頼んだ後で枠を動かしていても受け取ってよい。今の位置の結果だけが枠に反映される。

        失敗(None)は覚えない。そのコマを開き直すか操作すると、もう一度計算する
        """
        if job.session != self.number or job.roll is not self.roll:
            return False
        f = self._frames[job.analysis.frame_id]
        if d is not None:
            f.placed[job.center] = d
        if f.place == job.center and (f.pending or d is not None and f.decision is _BROKEN):
            f.generation += 1
            self._refresh(job.analysis.frame_id, failed=d is None)
        return True

    def _refresh(self, name: str, failed: bool = False) -> None:
        """設定か判定が変わった後に、枠を決め直す。failed は、今の位置の再判定に失敗したとき"""
        f = self._frames[name]
        if f.auto is None:
            return
        center = f.place
        found = f.auto if center is None or not self._decidable(f) else f.placed.get(center)
        f.pending = found is None and not failed
        if f.pending:
            return
        if found is None or found.box is None:
            f.decision = found or _BROKEN
            return
        f.decision = replace(found, box=move_edges(found.box, f.settings.edge_offset_mm))
        if f.settings.approved and not _still_approved(f):
            f.settings = replace(f.settings, **_UNAPPROVE)
            self._dirty = True
            if name not in self.unapproved:
                self.unapproved.append(name)
            log.warning("%s 枠の位置が変わったので、確定を外した", name)

    def stamp(self, name: str) -> Stamp:
        """画像の計算を頼むときの番号。帯は設定によらないので、session だけを比べる"""
        return Stamp(self.number, name, self._frames[name].generation)

    def is_current(self, stamp: Stamp) -> bool:
        return stamp.session == self.number and stamp.generation == self._frames[stamp.name].generation

    # ------------------------------------------------------------ 調べる

    @property
    def names(self) -> list[str]:
        return list(self._frames)

    @property
    def ready(self) -> bool:
        """ロール値が決まっていて、枠と向きの操作ができる"""
        return self.roll is not None and not self.analyzing

    @property
    def settling(self) -> bool:
        """写真の解析が終わり(中止を含む)、ロール値と枠を決めている"""
        return self.analyzing and not self._collecting

    @property
    def not_analyzed(self) -> list[str]:
        return [n for n, f in self._frames.items() if f.analysis is None]

    def settings(self, name: str) -> FrameSettings:
        """書き換えないこと"""
        return self._frames[name].settings

    def analysis(self, name: str) -> FrameAnalysis | None:
        """帯(strip)は持たないことがある。送り穴のないフィルムでは、座標が今の枠のものになる"""
        return self._frames[name].shown

    def frame(self, name: str) -> Frame | None:
        """解析と判定と設定。ロール値が決まるまでと、解析していないコマは None。

        設定は、今使えるものだけにする: 確かめられない確定は外し、枠が見つかるコマの四隅は除く(送り穴のないフィルムの
        四隅は、枠に反映してある)
        """
        f = self._frames[name]
        if not self.ready or f.auto is None:
            return None
        s = f.settings
        if s.approved and not _is_approved(f):
            s = replace(s, **_UNAPPROVE)
        if s.quad_px is not None and (self.by_quad or f.auto.box is not None):
            s = replace(s, quad_px=None)
        return Frame(f.shown, f.auto, f.decision, s)

    def box(self, name: str) -> FrameBox | None:
        """表示する枠。ロール値が決まるまでは、単独判定の仮の枠"""
        f = self._frames[name]
        if f.decision is not None:
            return f.decision.box
        return f.analysis and f.analysis.box0

    def is_pending(self, name: str) -> bool:
        return self._frames[name].pending

    def turns(self, name: str) -> int:
        """回転。反時計回り90度の回数"""
        f = self._frames[name]
        return total_turns(f.settings, f.auto)

    def category(self, name: str) -> Category:
        f = self._frames[name]
        s = f.settings
        if self.analyzing:
            return Category.ANALYZING
        if f.auto is None:
            return Category.NOT_ANALYZED
        if s.exclude:
            return Category.EXCLUDED
        if _is_approved(f):
            return Category.APPROVED
        # 確定を確かめられないコマと、動かした先の判定に失敗して枠がないコマも、要確認にする
        if s.approved or f.decision.box is None or f.auto.confidence in (Confidence.FAILED, Confidence.REVIEW):
            return Category.REVIEW
        if self.is_moved(name):
            return Category.MANUAL
        return Category.ESTIMATED if f.auto.confidence is Confidence.ESTIMATED else Category.AUTO

    def is_moved(self, name: str) -> bool:
        """手で枠を決めた、または辺を動かした"""
        f = self._frames[name]
        return f.place is not None or bool(f.settings.edge_offset_mm)

    def counts(self) -> Counter[Category]:
        return Counter(map(self.category, self._frames))

    def next_review(self, name: str) -> str | None:
        """次の要確認。後ろを先に探し、なければ先頭に戻る。最後に name 自身も見る。残っていなければ None"""
        names = self.names
        i = names.index(name) + 1
        return next((n for n in names[i:] + names[:i] if self.category(n) is Category.REVIEW), None)

    def candidates(self, name: str) -> list[float]:
        """枠を動かすときに吸着する、コマの中心の u [mm]。左から順"""
        f = self._frames[name]
        return candidates(f.analysis, self.roll, f.auto) if self._movable(f) else []

    def position(self, name: str) -> float | None:
        """今の枠の中心 u [mm]。手で指定してあれば、その位置。枠を動かせないコマは None"""
        f = self._frames[name]
        return self._position(f) if self._movable(f) else None

    def box_at(self, name: str, u: float) -> FrameBox | None:
        """枠を u [mm] へ動かしたときの枠。まだ判定していなければ None"""
        f = self._frames[name]
        d = f.placed.get(_center_px(f.analysis, u)) if self._movable(f) else None
        return d and d.box

    def can_step(self, name: str) -> bool:
        """隣の位置か、次の候補へ動かせる"""
        f = self._frames[name]
        return self.ready and f.auto is not None and bool(f.auto.others) if self.by_quad else self._movable(f)

    def can_edit(self, name: str) -> bool:
        """辺を動かせる"""
        f = self._frames[name]
        return self.ready and f.auto is not None and self._decidable(f) and not f.pending and f.decision.box is not None

    def can_approve(self, name: str) -> bool:
        """「この枠で確定」を押せる。再判定が終わるまでは押せない"""
        f = self._frames[name]
        if self.category(name) not in (Category.REVIEW, Category.ESTIMATED, Category.MANUAL) or f.pending:
            return False
        return f.decision.box is not None or not self.by_quad and f.auto.box is None and valid_quad(f.settings.quad_px)

    @staticmethod
    def _decidable(f: _State) -> bool:
        """位置を指定して判定できる。送り穴のないフィルムでは、自動の判定の計算に失敗していても、四隅だけで判定できる"""
        if f.auto is None:
            return False
        return f.analysis.focal is not None or f.auto is not _BROKEN and f.analysis.map is not None

    def _movable(self, f: _State) -> bool:
        """コマの並びに沿って動かせる"""
        return self.ready and not self.by_quad and self._decidable(f)

    @staticmethod
    def _position(f: _State) -> float:
        """今の枠の中心 u [mm]。手で指定してあれば、その位置"""
        if f.settings.center_px is not None:
            return float(px_to_film(f.analysis.map, f.settings.center_px)[0, 0])
        return f.auto.box.center

    # ------------------------------------------------------------ 操作(GUI設計書4.2)

    def move(self, name: str, u: float, gesture: object = None) -> bool:
        """枠の中心を u [mm] へ動かす。候補でなくてもよい。

        gesture: 1回のドラッグを1手にまとめるための目印。ドラッグごとに新しいもの(object() など)を渡す。ほかの操作も同じ
        """
        f = self._frames[name]
        if not self._movable(f) or not np.isfinite(u):
            return False
        center = _center_px(f.analysis, u)
        if center == f.settings.center_px:
            return False
        return self._change({name: {"center_px": center, "edge_offset_mm": {}, **_UNAPPROVE}}, gesture)

    def step(self, name: str, direction: int) -> bool:
        """隣の候補へ動かす。direction は、フィルム座標で +1=右、-1=左。送り穴のないフィルムでは、+1=次の候補、-1=前の候補"""
        f = self._frames[name]
        if self.by_quad:
            return self.can_step(name) and self._step_quad(name, direction)
        if not self._movable(f):
            return False
        here = self._position(f)
        # 自動の枠は候補から少しずれているので、近くの候補は今の位置とみなす
        apart = C.PHASE_TOL if f.settings.center_px is None else C.PHASE_TOL / 2
        ahead = [u for u in self.candidates(name) if (u - here) * direction > apart]
        return bool(ahead) and self.move(name, min(ahead, key=lambda u: abs(u - here)))

    def _step_quad(self, name: str, direction: int) -> bool:
        """自動の枠(0番)と、ほかの候補を順に。手で置いた四隅からは、次が1番の候補、前が自動の枠"""
        f = self._frames[name]
        places = [None, *f.auto.others]
        i = places.index(f.place) + direction if f.place in places else max(direction, 0)
        if not 0 <= i < len(places):
            return False
        quad = places[i] and list(places[i])
        return self._change({name: {"quad_px": quad, "edge_offset_mm": {}, **_UNAPPROVE}})

    def set_edge(self, name: str, side: str, mm: float, gesture: object = None) -> bool:
        """辺 side("L"、"R"、"T"、"B")を、検出した位置から mm だけ動かす"""
        f = self._frames[name]
        if side not in ("L", "R", "T", "B"):
            raise ValueError(f"side: {side}")
        if not self.can_edit(name) or not np.isfinite(mm):
            return False
        mm = round(float(np.clip(mm, -EDGE_MM, EDGE_MM)), 3)
        offsets = {k: v for k, v in (f.settings.edge_offset_mm | {side: mm}).items() if v}
        if offsets == f.settings.edge_offset_mm:
            return False
        return self._change({name: {"edge_offset_mm": offsets, **_UNAPPROVE}}, gesture)

    def set_quad(self, name: str, quad: Sequence[tuple[float, float]], gesture: object = None) -> bool:
        """四隅。元画像の座標で、見た目の左上から時計回り。ねじれていても受け取るが、確定はできない。

        送り穴のあるフィルムでは、送り穴が見つからないコマだけで使える。送り穴のないフィルムでは、どのコマでも使え、近くの縁に合わせる
        """
        f = self._frames[name]
        q = np.asarray(quad, float)
        if q.shape != (4, 2) or not np.isfinite(q).all():
            raise ValueError(f"quad: {quad}")
        if not self.ready or f.auto is None or f.analysis.size is None or not self.by_quad and f.auto.box is not None:
            return False
        points = [_rounded(p) for p in q]
        if points == f.settings.quad_px:
            return False
        return self._change({name: {"quad_px": points, "edge_offset_mm": {}, **_UNAPPROVE}}, gesture)

    def approve(self, name: str) -> bool:
        """この枠で確定"""
        if not self.can_approve(name):
            return False
        f = self._frames[name]
        box = f.decision.box
        edges = box and [_rounded(p) for p in film_to_px(f.shown.map, _edge_middles(box))]
        return self._change({name: {"approved": True, "approved_edges_px": edges}})

    def reset(self, name: str) -> bool:
        """枠を自動検出に戻す"""
        if not self.ready or self._frames[name].auto is None:
            return False
        return self._change({name: {"center_px": None, "edge_offset_mm": {}, "quad_px": None, **_UNAPPROVE}})

    def rotate(self, names: Iterable[str], quarters: int) -> bool:
        """今の向きから、反時計回りに90度 × quarters 回す。解析していないコマは、自動の向きが分からないので回さない"""
        if not self.ready:
            return False
        return self._change({n: {"quarter_turns": (self.turns(n) + quarters) % 4}
                             for n in names if self._frames[n].auto})

    def rotate_rest(self, name: str) -> bool:
        """以降のコマも同じ向きに。自動の向きから何回回したかを、最後のコマまで当てはめる"""
        f = self._frames[name]
        if not self.ready or f.auto is None:
            return False
        extra = self.turns(name) - auto_turns(f.auto)
        names = self.names
        rest = {n: (auto_turns(self._frames[n].auto) + extra) % 4
                for n in names[names.index(name) + 1:] if self._frames[n].auto}
        return self._change({n: {"quarter_turns": k} for n, k in rest.items() if k != self.turns(n)})

    def set_tone(self, names: Iterable[str], tone: ToneSettings, gesture: object = None) -> bool:
        gamma = None if tone.gamma is None else float(np.clip(tone.gamma, *GAMMA))
        black, white = float(np.clip(tone.black, *BLACK)), float(np.clip(tone.white, *WHITE))
        if not np.isfinite([gamma or 0, black, white]).all():
            raise ValueError(f"tone: {tone}")
        return self._change({n: {"tone": ToneSettings(gamma, black, white)} for n in names}, gesture)

    @property
    def can_tone_all(self) -> bool:
        """全コマがそろっている。ハーフ判では、写真を解析するまでコマの数が分からず、後から足したコマに効かない"""
        return self.format.single or not self.not_analyzed

    def tone_to_all(self, name: str) -> bool:
        """明るさを、全コマに適用"""
        return self.can_tone_all and self.set_tone(self.names, self._frames[name].settings.tone)

    def set_exclude(self, names: Iterable[str], exclude: bool) -> bool:
        return self._change({n: {"exclude": bool(exclude)} for n in names})

    def set_roll(self, **changes) -> bool:
        """フォルダ全体の設定。履歴には入れない。

        選べない値と、書き出し先が写真のフォルダのときは ValueError。設定は元のまま残る。
        判型(film_format)を変えると、コマの分け方が変わるので、解析の結果も捨てる。前の判型での設定は残る
        """
        new = replace(self.roll_settings, **changes)
        if new == self.roll_settings:
            return False
        check_roll(new)
        if "output_dir" in changes:
            output_folder(self.folder, new)
        if new.include_perforation != self.roll_settings.include_perforation:
            for f in self._frames.values():
                f.generation += 1
        other = new.film_format != self.roll_settings.film_format
        self.roll_settings = new
        self._dirty = True
        if other:
            self.replaced, self.unapproved = [], []
            self.discard_analysis()
        return True

    # ------------------------------------------------------------ 履歴

    @property
    def can_undo(self) -> bool:
        return self._allowed(self._history.next_undo)

    @property
    def can_redo(self) -> bool:
        return self._allowed(self._history.next_redo)

    def _allowed(self, values: Values) -> bool:
        """解析中は、枠と向きの操作を戻したり、やり直したりできない"""
        return bool(values) and (self.ready or all(v.keys() <= _ANYTIME for v in values.values()))

    def undo(self) -> list[str]:
        """元に戻し、変わったコマの名前を返す。その後で pending_jobs を頼む"""
        return self._apply(self._history.undo()) if self.can_undo else []

    def redo(self) -> list[str]:
        return self._apply(self._history.redo()) if self.can_redo else []

    def _change(self, wanted: Values, gesture: object = None) -> bool:
        before, after = {}, {}
        for name, values in wanted.items():
            s = self._frames[name].settings
            if new := {k: v for k, v in values.items() if v != getattr(s, k)}:
                before[name], after[name] = {k: getattr(s, k) for k in new}, new
        if not after:
            return False
        self._history.push(before, after, gesture)
        self._apply(after)
        return True

    def _apply(self, values: Values) -> list[str]:
        for name, new in values.items():
            f = self._frames[name]
            f.settings = replace(f.settings, **new)
            if _IMAGE & new.keys():
                f.generation += 1
            self._refresh(name)
            self._dirty = True
        return [n for n in self._frames if n in values]

    # ------------------------------------------------------------ 書き出しと保存

    @property
    def can_export(self) -> bool:
        """解析中や再判定中のコマがない"""
        return self.ready and not any(f.pending for f in self._frames.values())

    def export_plan(self, *, include_unreviewed: bool) -> ExportPlan:
        """書き出すコマ。解析していないコマは含まない(not_analyzed で分かる)"""
        if not self.can_export:
            raise RuntimeError("計算中のコマがある")
        frames = [x for n in self._frames if (x := self.frame(n))]
        return plan_export(self.folder, self.photos, frames, self.roll_settings, include_unreviewed=include_unreviewed)

    @property
    def needs_save(self) -> bool:
        """保存していない変更がある。保存しないフォルダ(can_save が False)では、いつも False"""
        return self._dirty and self.can_save

    def save(self) -> None:
        """変更があれば保存する。最後の変更の1秒後と、フォルダを閉じるときに呼ぶ。

        できなければ SettingsSaveError を出し、needs_save は True のまま残る
        """
        if not self.needs_save:
            return
        items = {f.saved_as: Item(f.settings, f.source) for f in self._frames.values() if f.settings != _AUTO}
        self._sidecar.save(self.roll_settings, items | self._absent)
        self._dirty = False


# ---------------------------------------------------------------- 枠と元画像の座標


def _rounded(p) -> tuple[float, float]:
    """元画像の座標は0.1pxまで(40px/mm の写真で0.0025mm)"""
    return round(float(p[0]), 1), round(float(p[1]), 1)


def _center_px(a: FrameAnalysis, u: float) -> Center:
    return _rounded(film_to_px(a.map, [(u, C.ROW_GAP / 2)])[0])


def _corners(quad: Sequence[Center] | None) -> Corners | None:
    return None if quad is None else tuple((float(x), float(y)) for x, y in quad)


def _edge_middles(b: FrameBox) -> list[tuple[float, float]]:
    """四辺(L、R、T、B)の中央 (u, v)"""
    u, v = b.center, (b.top.mid + b.bottom.mid) / 2
    return [(b.left.mid, v), (b.right.mid, v), (u, b.top.mid), (u, b.bottom.mid)]


def _is_approved(f: _State) -> bool:
    """確定が有効か。枠を求められないコマ(写真を読めない、計算の失敗など)では、確定を確かめられないので無効とみなす。

    次に開いたときに求められるかもしれないので、設定(approved)は消さない
    """
    s = f.settings
    if not s.approved or f.decision.box is not None:  # 枠があるコマの確定は、_refresh で確かめてある
        return s.approved
    by_quad = f.analysis.format is not None and f.analysis.format.film
    return s.approved_edges_px is None and not by_quad and f.auto.box is None and valid_quad(s.quad_px)  # 四隅を指定して確定したコマ


def _still_approved(f: _State) -> bool:
    """今の枠が、確定したときの枠と同じとみなせるか(本体編8.1)"""
    saved, box = f.settings.approved_edges_px, f.decision.box
    if saved is None:
        return False
    was, now = px_to_film(f.shown.map, saved), np.array(_edge_middles(box))
    d = np.abs(was - now)
    return bool(max(d[0, 0], d[1, 0], d[2, 1], d[3, 1]) < MOVED_MM)
