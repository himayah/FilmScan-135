"""アプリが使う、写真のフォルダの外の置き場所。"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def local_data() -> Path:
    """%LOCALAPPDATA%/filmscan135。Mac では ~/Library/Application Support/filmscan135。作るのは使う側"""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "filmscan135"
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / "AppData" / "Local") / "filmscan135"
