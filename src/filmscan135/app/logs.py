"""ログ(設計書9章)。画面のアプリにはコンソールがないので、必ずファイルに残す。CLIも同じファイルに書く。"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .paths import local_data

MAX_BYTES, FILES = 2_000_000, 5


class _File(RotatingFileHandler):
    """ほかの filmscan135 が同じファイルを開いている間は、名前を変えられない。大きさの上限を超えても、そのまま書き足す
    (標準の動作では、上限を超えた後の記録がすべて失われる)"""

    def shouldRollover(self, record: logging.LogRecord) -> bool:
        if not super().shouldRollover(record):
            return False
        if self.stream:
            self.stream.close()
            self.stream = None  # 書くときに、また開かれる
        try:
            os.rename(self.baseFilename, self.baseFilename)  # 名前を変えられるかどうかだけを調べる
        except OSError:
            return False
        return True


def start_log() -> logging.Handler | None:
    """ログをファイルに書き始める。書けなければ None(ログがなくても、アプリは動かす)"""
    path = local_data() / "logs" / "filmscan135.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = _File(path, maxBytes=MAX_BYTES, backupCount=FILES, encoding="utf-8", errors="backslashreplace")
    except OSError:
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return handler


@contextmanager
def logging_to_file() -> Iterator[None]:
    """with の間だけ、ログをファイルに書く"""
    handler = start_log()
    try:
        yield
    finally:
        if handler is not None:
            logging.getLogger().removeHandler(handler)
            handler.close()
