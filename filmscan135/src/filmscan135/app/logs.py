"""ログ(設計書9章)。画面のアプリにはコンソールがないので、必ずファイルに残す。"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .paths import local_data

MAX_BYTES, FILES = 2_000_000, 5


def start_log() -> Path | None:
    """ログのファイルを返す。作れなければ None(ログがなくても、アプリは動かす)"""
    path = local_data() / "logs" / "filmscan135.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=FILES, encoding="utf-8", errors="backslashreplace")
    except OSError:
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return path
