"""Undo/Redoマネージャー（詳細設計書 6.3節）。"""

from __future__ import annotations

from filmscan.core.models import ProcessingSettings


class UndoRedoManager:
    def __init__(self, max_history: int = 50):
        self._max_history = max_history
        self._undo_stack: list[ProcessingSettings] = []
        self._redo_stack: list[ProcessingSettings] = []
        self._last_after: ProcessingSettings | None = None

    def push(self, before: ProcessingSettings, after: ProcessingSettings) -> None:
        self._undo_stack.append(before)
        if len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._last_after = after

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> ProcessingSettings:
        if not self.can_undo():
            raise IndexError("undo履歴がありません")
        before = self._undo_stack.pop()
        self._redo_stack.append(self._last_after)
        self._last_after = before
        return before

    def redo(self) -> ProcessingSettings:
        if not self.can_redo():
            raise IndexError("redo履歴がありません")
        after = self._redo_stack.pop()
        self._undo_stack.append(self._last_after)
        self._last_after = after
        return after
