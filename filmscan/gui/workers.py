"""重い処理のバックグラウンド実行用ワーカー（詳細設計書 6.5節）。"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, Signal


class WorkerSignals(QObject):
    finished = Signal(object)
    failed = Signal(Exception)


class FunctionWorker(QRunnable):
    """任意の同期関数をQThreadPool上で実行し、結果またはエラーをシグナルで通知する。

    imaging層・app_logic層の関数自体はスレッドを意識しない同期関数のままとし、
    スレッド管理はGUI層がこのクラスを介して担当する（6.5節の方針）。
    """

    def __init__(self, fn: Callable[[], Any]):
        super().__init__()
        self._fn = fn
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(exc)
        else:
            self.signals.finished.emit(result)
