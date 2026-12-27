"""次に起動したときのために覚えておくこと(GUI設計書1章)。写真ごとの設定は app.sidecar。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QSettings

from ..app.paths import local_data

RECENT = 8  # 覚えておくフォルダの数


class Memory:
    def __init__(self) -> None:
        self._q = QSettings(str(local_data() / "window.ini"), QSettings.Format.IniFormat)

    @property
    def recent(self) -> list[Path]:
        """最近使ったフォルダ。新しい順"""
        found = self._q.value("recent") or []
        return [Path(x) for x in ([found] if isinstance(found, str) else found)]

    def add_recent(self, folder: Path) -> None:
        old = [p for p in self.recent if str(p).casefold() != str(folder).casefold()]
        self._q.setValue("recent", [str(p) for p in [folder, *old][:RECENT]])

    @property
    def geometry(self) -> QByteArray | None:
        value = self._q.value("geometry")
        return value if isinstance(value, QByteArray) else None

    @geometry.setter
    def geometry(self, value: QByteArray) -> None:
        self._q.setValue("geometry", value)
        self._q.sync()
