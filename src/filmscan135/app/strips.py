"""検出用の帯の置き場所(設計書4.3)。コマが多いロールでは、メモリではなく一時フォルダに置く。"""

from __future__ import annotations

import ctypes
import itertools
import logging
import os
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..core.models import FrameAnalysis
from .paths import local_data

log = logging.getLogger(__name__)

IN_MEMORY = 50  # これを超えるコマ数なら、ファイルに置く。帯は1枚6〜8MB。送り穴のないフィルムの写真は約12MBなので、2コマと数える

_opened = itertools.count(1)


class StripStore:
    """put はメインスレッドで、load は裏の計算から呼ぶ"""

    def __init__(self, n_frames: int):
        self.closed = False
        self._folder: Path | None = None
        if n_frames <= IN_MEMORY:
            return
        folder = local_data() / "cache" / f"{os.getpid()}_{next(_opened)}"
        try:
            shutil.rmtree(folder, ignore_errors=True)  # 同じプロセス番号だった、前のアプリの残り
            folder.mkdir(parents=True, exist_ok=True)
            self._folder = folder
        except OSError as ex:
            log.warning("帯の一時フォルダを作れないので、メモリに置く: %s", ex)

    def _path(self, a: FrameAnalysis) -> Path:
        # | は Windows のファイル名に使えない。Mac では写真の名前にも使えるので、置き換えると別の写真と重なりうる
        name = a.frame_id.replace("|", "_") if sys.platform == "win32" else a.frame_id
        return self._folder / f"{name}.npy"

    def put(self, a: FrameAnalysis) -> FrameAnalysis:
        """帯をファイルに移し、帯を持たない解析結果を返す。移さないとき、移せないときは、そのまま返す"""
        if self._folder is None or a.strip is None:
            return a
        path = self._path(a)
        try:
            np.save(path, a.strip, allow_pickle=False)
        except OSError as ex:
            log.warning("%s 帯を一時フォルダに書けないので、メモリに置く: %s", a.frame_id, ex)
            _remove(path)
            return a
        return replace(a, strip=None)

    def load(self, a: FrameAnalysis) -> FrameAnalysis:
        """帯を持つ解析結果"""
        if a.strip is not None or a.map is None and a.focal is None:  # 送り穴のないフィルムでは、枠が見つからなくても写真を置いてある
            return a
        return replace(a, strip=np.load(self._path(a), allow_pickle=False))

    def close(self) -> None:
        self.closed = True
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)  # 読んでいる最中のものが残っても、次の起動時に消える


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def clean_cache() -> None:
    """動いていないアプリが残した帯を消す。起動時に1回呼ぶ"""
    root = local_data() / "cache"
    try:
        found = list(root.iterdir()) if root.is_dir() else []
    except OSError as ex:  # 片付けられないだけで、起動を止めない
        log.warning("一時フォルダを調べられない: %s", ex)
        return
    for p in found:
        m = re.fullmatch(r"(\d+)_\d+", p.name)
        if m and not _is_running(int(m[1])):
            log.info("前回の一時ファイルを消す: %s", p)
            shutil.rmtree(p, ignore_errors=True)


if sys.platform == "win32":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    _kernel32.OpenProcess.restype = ctypes.c_void_p
    _kernel32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    _kernel32.WaitForSingleObject.restype = ctypes.c_ulong
    _kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    _SYNCHRONIZE, _WAIT_OBJECT_0, _ERROR_INVALID_PARAMETER = 0x00100000, 0, 87

    def _is_running(pid: int) -> bool:
        """はっきりしないときは、動いているとみなす(使っている帯を消さないため)"""
        if pid >= 2**32:
            return False
        handle = _kernel32.OpenProcess(_SYNCHRONIZE, False, pid)
        if not handle:
            return ctypes.get_last_error() != _ERROR_INVALID_PARAMETER  # その番号のプロセスがない
        try:
            return _kernel32.WaitForSingleObject(handle, 0) != _WAIT_OBJECT_0
        finally:
            _kernel32.CloseHandle(handle)
else:
    def _is_running(pid: int) -> bool:
        """はっきりしないときは、動いているとみなす(使っている帯を消さないため)"""
        try:
            os.kill(pid, 0)  # 0 は、プロセスがあるかを調べるだけで、何も送らない
        except (ProcessLookupError, OverflowError):
            return False
        except OSError:  # ほかの利用者のプロセスなど
            pass
        return True
