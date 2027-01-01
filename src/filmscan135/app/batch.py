"""並列処理: 全コマの解析(第1パス)と書き出し(設計書6章、8.2)。

どちらも子プロセスで行う。スレッドでは速くならないため。画面からは、裏のスレッドで Workers.analyze などを回す。
"""

from __future__ import annotations

import ctypes
import logging
import multiprocessing
import os
import signal
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from enum import Enum
from logging.handlers import QueueHandler
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread

import cv2
import numpy as np

from ..core.exceptions import FilmScanError, WorkerError
from ..core.models import (
    Confidence,
    FrameAnalysis,
    FrameBox,
    FrameDecision,
    FrameFormat,
    FrameSettings,
    RollSettings,
    ToneSettings,
)
from ..imaging import pipeline, quad_pipeline
from ..imaging.constants import FULL
from ..imaging.contact_sheet import draw, thumbnail
from ..imaging.names import split_name
from ..imaging.quad_roll import Group
from ..imaging.render import auto_turns, finish, render_export, render_quad
from ..imaging.saver import EXTENSIONS, destination, save, save_sheet
from .strips import StripStore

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


class _MacMemory(ctypes.Structure):
    """vm_statistics64(mach/vm_statistics.h)。単位はページ"""

    _fields_ = [(name, ctypes.c_uint32) for name in ("free", "active", "inactive", "wire")] + [
        ("counts1", ctypes.c_uint64 * 9), ("purgeable", ctypes.c_uint32), ("speculative", ctypes.c_uint32),
        ("counts2", ctypes.c_uint64 * 4), ("pages", ctypes.c_uint32 * 4), ("uncompressed", ctypes.c_uint64)]


def _mac_free_memory_gb() -> float:
    """すぐ使えるメモリ。空きと、しばらく使われていない分(ファイルのキャッシュなど)を合わせる"""
    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    system.mach_host_self.restype = ctypes.c_uint32
    system.host_statistics64.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
    s = _MacMemory()
    count = ctypes.c_uint32(ctypes.sizeof(s) // 4)
    if error := system.host_statistics64(system.mach_host_self(), 4, ctypes.byref(s), ctypes.byref(count)):  # 4 = HOST_VM_INFO64
        raise OSError(f"host_statistics64: {error}")
    return (s.free + s.inactive) * os.sysconf("SC_PAGE_SIZE") / 2**30


def free_memory_gb() -> float:
    if sys.platform == "darwin":
        return _mac_free_memory_gb()
    s = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise ctypes.WinError()
    return s.ullAvailPhys / 2**30


# ---------------------------------------------------------------- 子プロセスの中で動くもの

_stop = None  # 中止の合図。親プロセスと共有する
_records: SimpleQueue[logging.LogRecord] = SimpleQueue()  # 子プロセスの記録。結果と一緒に親へ渡す


def _start(flag) -> None:
    global _stop
    _stop = flag
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C は親だけが受け、処理中のファイルを片付けてから終わる
    cv2.setNumThreads(1)
    root = logging.getLogger()
    root.addHandler(QueueHandler(_records))
    root.setLevel(logging.INFO)  # 親(start_log)と同じ。既定の WARNING のままだと、格子の値が残らない
    Thread(target=_follow_parent, daemon=True).start()


def _follow_parent() -> None:
    """アプリが強制終了されたら、子プロセスも終わる。残ると、結果を渡せないままメモリを使い続ける"""
    multiprocessing.parent_process().join()
    os._exit(1)


def _with_records(func: Callable, job: object) -> tuple[object, list[logging.LogRecord]]:
    """(func(job), その間の記録)。子プロセスにはログのファイルがなく、渡さなければ記録が消える"""
    result = func(job)
    return result, [_records.get() for _ in range(_records.qsize())]


def _analyze(task: tuple[Path, FrameFormat]) -> list[FrameAnalysis] | None:
    return None if _stop.is_set() else pipeline.analyze_photo(*task)


def _decide(task: tuple[FrameAnalysis, StripStore, tuple[Group, ...]]) -> FrameDecision | None:
    a, strips, known = task
    return None if _stop.is_set() else decide_quad(a, strips, known)


def decide_quad(a: FrameAnalysis, strips: StripStore, known: tuple[Group, ...], quad=None) -> FrameDecision | None:
    """送り穴のないフィルムの最終決定。計算に失敗したら None(1コマの失敗で、ほかのコマの処理を止めない)"""
    try:
        return quad_pipeline.decide(strips.load(a), known, quad)
    except Exception:
        log.exception("%s 判定に失敗", a.frame_id)
        return None


def _export(task: tuple[ExportJob, RollSettings]) -> ExportResult | None:
    job, r = task
    if _stop.is_set():
        return None
    try:
        a = job.analysis
        skip = destination(job.dst, r.on_conflict) is None
        if skip and not r.contact_sheet:  # 描く前に分かるので、時間をかけない
            return ExportResult(a.frame_id, ExportStatus.SKIPPED)
        if job.box is not None:
            img = render_export(a.path, a, job.box, job.tone, r.include_perforation)
        else:
            img = render_quad(a.path, job.quad_px, job.tone, aspect=(a.format or FULL).quad_aspect)
        img = finish(img, r.mirror, job.turns)
        path = None if skip else save(img, a.path, job.dst, r, _stop.is_set)
        if path is None and _stop.is_set():
            return None
        return ExportResult(a.frame_id, ExportStatus.SAVED if path else ExportStatus.SKIPPED, path,
                            small=thumbnail(img) if r.contact_sheet else None)
    except FilmScanError as ex:
        log.error("%s 書き出しに失敗: %s", job.analysis.frame_id, ex)
        return ExportResult(job.analysis.frame_id, ExportStatus.FAILED, error=ex.user_message, detail=str(ex))
    except Exception as ex:  # 1枚の失敗で、ほかのコマの書き出しを止めない
        log.exception("%s 書き出しに失敗", job.analysis.frame_id)
        return ExportResult(job.analysis.frame_id, ExportStatus.FAILED, error=FilmScanError.user_message,
                            detail=f"{type(ex).__name__}: {ex}")


# ---------------------------------------------------------------- 書き出すコマ


class ExportStatus(str, Enum):
    SAVED = "saved"
    SKIPPED = "skipped"  # 同じ名前のファイルがあった
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, eq=False)
class ExportResult:
    frame_id: str
    status: ExportStatus
    path: Path | None = None
    error: str | None = None  # 画面に出す文言
    detail: str | None = None  # 詳しい理由。CLIが表示する
    small: np.ndarray | None = None  # コンタクトシートに載せる画像。作るときだけ入る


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


def _export_name(name: str, names: dict[str, str]) -> str:
    """コマの書き出すファイル名。names は export_names の結果。ハーフ判では、写真の名前に番号を足す(IMG_1_2_positive.jpg)。

    番号はいつも付くので、ほかの写真の名前(IMG_1_2.HEIC など)とは重ならない
    """
    photo, number = split_name(name)
    if number is None:
        return names[photo]
    stem, _, extension = names[photo].rpartition("_positive.")
    return f"{stem}_{number}_positive.{extension}"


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
        plan.jobs.append(ExportJob(replace(f.analysis, strip=None, found=()), f.decision.box, s.quad_px, s.tone, f.turns,
                                   out / _export_name(name, names)))
    return plan


# ---------------------------------------------------------------- コンタクトシート


class ContactSheet:
    """書き出したコマを1枚に並べた画像。

    載せるのは、書き出したコマと、同じ名前のファイルがあるので書き出さなかったコマ。失敗したコマを
    もう一度書き出すときに同じものを使えば、全部のコマで作り直す
    """

    def __init__(self, folder: Path, jobs: Sequence[ExportJob], r: RollSettings):
        name = Path(folder).resolve().name
        self.path: Path | None = None  # 保存した場所
        self.error: str | None = None  # 作れなかったときの、画面に出す文言
        self._title = name
        self._dst = output_folder(folder, r) / (f"{name}_コンタクトシート.jpg" if name else "コンタクトシート.jpg")
        self._names = {j.analysis.frame_id: j.dst.stem.removesuffix("_positive") for j in jobs}  # 並べる順
        self._r = r
        self._small: dict[str, np.ndarray] = {}

    def collect(self, results: Iterable[ExportResult], cancel: Event | None = None) -> Iterator[ExportResult]:
        """書き出しの結果をそのまま返しながら画像をため、最後に保存する。中止したら作らない"""
        for x in results:
            if x.small is not None:
                self._small[x.frame_id] = x.small
            yield x
        if self._small and not (cancel is not None and cancel.is_set()):
            self._save()

    def _save(self) -> None:
        """「書き出さない」の設定でも、番号を付けて作る。前のものとは、載っているコマが違うことがあるため"""
        self.error = None
        dst, on_conflict = self._dst, "overwrite" if self._r.on_conflict == "overwrite" else "suffix"
        if self.path is not None:
            dst, on_conflict = self.path, "overwrite"  # 自分が作ったものを置き換える
        try:
            img = draw(self._title, [(text, self._small[n]) for n, text in self._names.items() if n in self._small])
            self.path = save_sheet(img, dst, on_conflict, self._r.jpeg_quality)
        except Exception as ex:  # コマの書き出しは済んでいるので、その結果を失わないようにする
            log.error("コンタクトシートを作れない: %s: %s", type(ex).__name__, ex, exc_info=not isinstance(ex, FilmScanError))
            self.error = ex.user_message if isinstance(ex, FilmScanError) else FilmScanError.user_message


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

    def analyze(self, paths: Sequence[Path], cancel: Event | None = None, fmt: FrameFormat = FULL) -> Iterator[FrameAnalysis]:
        """第1パス。順番は終わった順で、同じ写真のコマは続けて返す。中止したら、残りは返さない"""
        log.info("解析を始める %d枚 %s", len(paths), paths[0].parent if paths else "")
        for _, found in self._run(_analyze, [(p, fmt) for p in paths], cancel):
            yield from found or ()

    def decide(self, analyses: Sequence[FrameAnalysis], strips: StripStore, known: tuple[Group, ...],
               cancel: Event | None = None) -> Iterator[tuple[str, FrameDecision | None]]:
        """送り穴のないフィルムの第2パス。(コマの名前, 判定) を、終わった順に。失敗か中止なら None。

        1コマに数秒かかるので、子プロセスで行う(135は速いので、画面のプロセスの中で行う)
        """
        for i, d in self._run(_decide, [(a, strips, known) for a in analyses], cancel):
            yield analyses[i].frame_id, d

    def export(self, jobs: Sequence[ExportJob], r: RollSettings, cancel: Event | None = None) -> Iterator[ExportResult]:
        """書き出し。中止したら、残りは CANCELLED で返す。処理中だったファイルは残さない"""
        log.info("書き出しを始める %dコマ %s", len(jobs), jobs[0].dst.parent if jobs else "")
        for i, result in self._run(_export, [(job, r) for job in jobs], cancel):
            yield result or ExportResult(jobs[i].analysis.frame_id, ExportStatus.CANCELLED)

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
                waiting[self._pool.submit(_with_records, func, job)] = i
            while waiting:
                if cancel is not None and cancel.is_set():
                    stop()
                done, _ = wait(waiting, _POLL, FIRST_COMPLETED)
                for f in done:
                    i = waiting.pop(f)
                    result, records = (None, ()) if f.cancelled() else f.result()
                    for r in records:
                        logging.getLogger(r.name).handle(r)
                    yield i, result
        except BrokenProcessPool as ex:
            raise WorkerError(str(ex)) from ex
        finally:  # 途中で呼び出し側がやめたときも、処理中のものが終わってから次を始める
            if waiting:
                stop()
                wait(waiting)
            self._flag.clear()
