"""並列処理: 全コマの解析(第1パス)と書き出し(設計書6章、8.2)。

どちらも子プロセスで行う。スレッドでは速くならないため。画面からは、裏のスレッドで Workers.analyze などを回す。
"""

from __future__ import annotations

import ctypes
import logging
import multiprocessing
import os
import signal
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from threading import Event

import cv2

from ..core.exceptions import FilmScanError, WorkerError
from ..core.models import Confidence, FrameAnalysis, FrameBox, FrameDecision, FrameSettings, RollSettings, ToneSettings
from ..imaging import pipeline
from ..imaging.render import auto_turns, finish, render_export, render_quad
from ..imaging.saver import EXTENSIONS, destination, save

log = logging.getLogger(__name__)

WORKERS_MAX = 8
WORKER_GB = 1.3  # 1プロセスが使うメモリの見積もり
_POLL = 0.1  # 中止の指示を調べる間隔 [秒]


# ---------------------------------------------------------------- 並列数


def worker_count(free_gb: float, cpus: int) -> int:
    """空きメモリとCPUの数から決める、子プロセスの数"""
    return max(1, min(WORKERS_MAX, cpus - 1, int(free_gb / WORKER_GB)))


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def free_memory_gb() -> float:
    s = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise ctypes.WinError()
    return s.ullAvailPhys / 2**30


# ---------------------------------------------------------------- 子プロセスの中で動くもの

_stop = None  # 中止の合図。親プロセスと共有する


def _start(flag) -> None:
    global _stop
    _stop = flag
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C は親だけが受け、処理中のファイルを片付けてから終わる
    cv2.setNumThreads(1)


def _analyze(path: Path) -> FrameAnalysis | None:
    return None if _stop.is_set() else pipeline.analyze(path)


def _export(task: tuple[ExportJob, RollSettings]) -> ExportResult | None:
    job, r = task
    if _stop.is_set():
        return None
    try:
        a = job.analysis
        if destination(job.dst, r.on_conflict) is None:  # 描く前に分かるので、時間をかけない
            return ExportResult(a.frame_id, ExportStatus.SKIPPED)
        if job.box is not None:
            img = render_export(a.path, a, job.box, job.tone, r.include_perforation)
        else:
            img = render_quad(a.path, job.quad_px, job.tone)
        path = save(finish(img, r.mirror, job.turns), a.path, job.dst, r, _stop.is_set)
        if path is None:
            return None if _stop.is_set() else ExportResult(a.frame_id, ExportStatus.SKIPPED)
        return ExportResult(a.frame_id, ExportStatus.SAVED, path)
    except FilmScanError as ex:
        return ExportResult(job.analysis.frame_id, ExportStatus.FAILED, error=ex.user_message, detail=str(ex))
    except Exception as ex:  # 1枚の失敗で、ほかのコマの書き出しを止めない
        return ExportResult(job.analysis.frame_id, ExportStatus.FAILED, error=FilmScanError.user_message,
                            detail=f"{type(ex).__name__}: {ex}")


# ---------------------------------------------------------------- 書き出すコマ


class ExportStatus(str, Enum):
    SAVED = "saved"
    SKIPPED = "skipped"  # 同じ名前のファイルがあった
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class ExportResult:
    frame_id: str
    status: ExportStatus
    path: Path | None = None
    error: str | None = None  # 画面に出す文言
    detail: str | None = None  # ログに残す理由


@dataclass(frozen=True, eq=False)
class ExportJob:
    analysis: FrameAnalysis  # 帯は要らないので持たない
    box: FrameBox | None  # None なら quad_px で切り出す
    quad_px: list[tuple[float, float]] | None
    tone: ToneSettings
    turns: int
    dst: Path


@dataclass(frozen=True, eq=False)
class Frame:
    """1コマの、解析と判定と設定"""

    analysis: FrameAnalysis
    auto: FrameDecision  # 手動の位置を除いた自動判定。要確認かどうかと、自動の回転に使う
    decision: FrameDecision  # 手動の指定を反映した判定。枠に使う
    settings: FrameSettings = field(default_factory=FrameSettings)

    @property
    def unreviewed(self) -> bool:
        """要確認(四隅を指定したコマを含む)で、利用者がまだ確定していない"""
        return self.auto.confidence in (Confidence.REVIEW, Confidence.FAILED) and not self.settings.approved

    @property
    def turns(self) -> int:
        """回転。手で決めた回数、なければ自動(4.10)"""
        return total_turns(self.settings, self.auto)


def total_turns(s: FrameSettings, auto: FrameDecision | None) -> int:
    return auto_turns(auto) if s.quarter_turns is None else s.quarter_turns


@dataclass(frozen=True, eq=False)
class ExportPlan:
    jobs: list[ExportJob]
    unreviewed: list[str]  # 確定していない要確認のコマ。include_unreviewed なら jobs にも入っている
    no_frame: list[str]  # 枠を決められず、四隅も指定されていないコマ
    excluded: list[str]  # 「書き出さない」にしたコマ


def export_names(photos: Sequence[Path], output_format: str) -> dict[str, str]:
    """写真のファイル名 → 書き出すファイル名。拡張子だけが違う写真があれば、両方に元の拡張子を付ける。

    photos にはフォルダの全部の写真を渡す。書き出すコマを選び直しても名前が変わらないように
    """
    stems = {p.name: p.stem for p in photos}
    while True:
        same: dict[str, list[Path]] = {}
        for p in photos:
            same.setdefault(stems[p.name].casefold(), []).append(p)
        clash = [p for v in same.values() if len(v) > 1 for p in v if stems[p.name] == p.stem]
        if not clash:
            return {name: f"{stem}_positive{EXTENSIONS[output_format]}" for name, stem in stems.items()}
        for p in clash:
            stems[p.name] = f"{p.stem}_{p.suffix[1:]}"


def output_folder(folder: Path, r: RollSettings) -> Path:
    """書き出し先。写真のフォルダそのものは選べない(次に開いたとき、書き出した画像がコマとして読まれるため)"""
    out = Path(r.output_dir) if r.output_dir else Path(folder) / "positive"
    if out.resolve() == Path(folder).resolve():
        raise ValueError("書き出し先に、写真のフォルダそのものは選べません")
    return out


def plan_export(folder: Path, photos: Sequence[Path], frames: Sequence[Frame], r: RollSettings, *,
                include_unreviewed: bool) -> ExportPlan:
    """書き出すコマを決める。確定していない要確認のコマの扱いは、呼び出し側が必ず指定する"""
    out, names = output_folder(folder, r), export_names(photos, r.output_format)
    plan = ExportPlan([], [], [], [])
    for f in frames:
        name, s = f.analysis.frame_id, f.settings
        if s.exclude:
            plan.excluded.append(name)
            continue
        if f.decision.box is None and s.quad_px is None:
            plan.no_frame.append(name)
            continue
        if f.unreviewed:
            plan.unreviewed.append(name)
            if not include_unreviewed:
                continue
        plan.jobs.append(ExportJob(replace(f.analysis, strip=None), f.decision.box, s.quad_px, s.tone, f.turns,
                                   out / names[name]))
    return plan


# ---------------------------------------------------------------- 子プロセスの管理


class Workers:
    """解析と書き出しの子プロセス。with で使う。

    analyze と export は、終わったものから順に返す。cancel(threading.Event)を立てると、始めていないものを
    取りやめ、処理中のものが終わるのを待って止まる
    """

    def __init__(self, n: int | None = None):
        self.n = n or worker_count(free_memory_gb(), os.cpu_count() or 1)
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # 子プロセスに引き継ぐ。行列の計算でスレッドを増やさない
        context = multiprocessing.get_context("spawn")
        self._flag = context.Event()
        self._pool = ProcessPoolExecutor(self.n, mp_context=context, initializer=_start, initargs=(self._flag,))
        log.info("子プロセス %d個", self.n)

    def __enter__(self) -> Workers:
        return self

    def __exit__(self, *_) -> None:
        self._pool.shutdown(cancel_futures=True)

    def analyze(self, paths: Sequence[Path], cancel: Event | None = None) -> Iterator[FrameAnalysis]:
        """第1パス。順番は終わった順。中止したら、残りは返さない"""
        for _, a in self._run(_analyze, paths, cancel):
            if a is not None:
                yield a

    def export(self, jobs: Sequence[ExportJob], r: RollSettings, cancel: Event | None = None) -> Iterator[ExportResult]:
        """書き出し。中止したら、残りは CANCELLED で返す。処理中だったファイルは残さない"""
        for i, result in self._run(_export, [(job, r) for job in jobs], cancel):
            result = result or ExportResult(jobs[i].analysis.frame_id, ExportStatus.CANCELLED)
            if result.status is ExportStatus.FAILED:
                log.error("%s 書き出しに失敗: %s", result.frame_id, result.detail)
            yield result

    def _run(self, func: Callable, jobs: Sequence, cancel: Event | None) -> Iterator[tuple[int, object]]:
        """(何番目か, 結果)。中止で行わなかったものの結果は None"""
        def stop() -> None:
            self._flag.set()  # 始まってしまったものは、これを見て取りやめる
            for f in waiting:
                f.cancel()

        waiting: dict[Future, int] = {}
        try:
            for i, job in enumerate(jobs):
                if cancel is not None and cancel.is_set():
                    self._flag.set()
                waiting[self._pool.submit(func, job)] = i
            while waiting:
                if cancel is not None and cancel.is_set():
                    stop()
                done, _ = wait(waiting, _POLL, FIRST_COMPLETED)
                for f in done:
                    yield waiting.pop(f), None if f.cancelled() else f.result()
        except BrokenProcessPool as ex:
            raise WorkerError(str(ex)) from ex
        finally:  # 途中で呼び出し側がやめたときも、処理中のものが終わってから次を始める
            if waiting:
                stop()
                wait(waiting)
            self._flag.clear()
