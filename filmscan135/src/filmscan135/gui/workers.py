"""裏の計算(GUI設計書6.2)。結果は、必ずメインスレッドで受け取る。

Pool は、画像と再判定(スレッド)。Batch は、解析と書き出し(app.batch の子プロセスを、裏のスレッドで回す)。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot

log = logging.getLogger(__name__)


class _Main(QObject):
    """どのスレッドからでも、メインスレッドに処理を渡す"""

    _call = Signal(object)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._closed = False
        self._call.connect(self._run, Qt.ConnectionType.QueuedConnection)

    def post(self, f: Callable[[], None]) -> None:
        if not self._closed:
            self._call.emit(f)

    @Slot(object)
    def _run(self, f: Callable[[], None]) -> None:
        if not self._closed:
            f()

    def close(self) -> None:
        """この後に届いた結果は捨てる"""
        self._closed = True


class _Task(QRunnable):
    def __init__(self, main: _Main, work: Callable[[], object], done: Callable[[object, Exception | None], None]):
        super().__init__()
        self._main, self._work, self._done = main, work, done

    def run(self) -> None:
        result, error = None, None
        try:
            result = self._work()
        except Exception as ex:  # 失敗も結果として渡す。スレッドの中で消えないように
            log.exception("裏の計算に失敗")
            error = ex
        done = self._done
        self._main.post(lambda: done(result, error))


class Pool(QObject):
    """スレッドの組。work を裏で行い、done(結果, 例外) をメインスレッドで呼ぶ"""

    def __init__(self, threads: int, parent: QObject | None = None):
        super().__init__(parent)
        self._main = _Main(self)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(threads)

    @property
    def threads(self) -> int:
        return self._pool.maxThreadCount()

    def set_threads(self, n: int) -> None:
        self._pool.setMaxThreadCount(n)

    def submit(self, work: Callable[[], object], done: Callable[[object, Exception | None], None]) -> None:
        self._pool.start(_Task(self._main, work, done))

    def close(self) -> None:
        """待っているものを取りやめ、動いているものが終わるのを待つ"""
        self._main.close()
        self._pool.clear()
        self._pool.waitForDone()


class Batch(QObject):
    """結果を1つずつ返す長い処理。続けて始めたときは、前のものが止まるのを待ってから動く"""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._main = _Main(self)
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()

    def start(self, work: Callable[[threading.Event], Iterable], item: Callable[[object], None],
              done: Callable[[Exception | None], None]) -> None:
        """work(中止の合図) が返すものを、1つずつ item に渡す。最後に(中止しても、失敗しても)done(例外) を呼ぶ"""
        self.cancel()
        cancel = self._cancel = threading.Event()
        before = self._thread

        def run() -> None:
            if before is not None:
                before.join()
            error = None
            try:
                for x in work(cancel):
                    self._main.post(lambda x=x: item(x))
            except Exception as ex:
                log.exception("解析か書き出しが途中で止まった")
                error = ex
            self._main.post(lambda: done(error))

        self._thread = threading.Thread(target=run, name="batch")
        self._thread.start()

    def cancel(self) -> None:
        """始めていないものを取りやめる。処理中のものの結果は、この後も届く"""
        self._cancel.set()

    def close(self) -> None:
        self._main.close()
        self.cancel()
        if self._thread is not None:
            self._thread.join()
