"""画面のアプリを動かす。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ..app.strips import clean_cache
from ..core.exceptions import FilmScanError
from . import strings, theme
from .main_window import MainWindow
from .parts import tell

log = logging.getLogger(__name__)


def run(argv: list[str]) -> int:
    app = QApplication(argv)
    app.setApplicationName(strings.APP)
    theme.dress(app)
    window = MainWindow()
    _report_errors(window)
    window.show()
    clean_cache()
    if len(argv) > 1:  # フォルダを渡して起動した
        QTimer.singleShot(0, window, lambda: window.open_folder(Path(argv[1])))
    return app.exec()


def _report_errors(window: MainWindow) -> None:
    """予想していない例外を、ログに残して知らせる。コンソールがないので、何もしないと誰も気づかない"""
    showing = False

    def hook(kind, error, trace) -> None:
        nonlocal showing
        log.critical("予想していない例外", exc_info=(kind, error, trace))
        if showing or issubclass(kind, KeyboardInterrupt):
            return
        showing = True  # 知らせている間に同じ例外が続いても、重ねて出さない
        try:
            tell(window, f"{FilmScanError.user_message}。\n続けて使えますが、同じことが続くときは、アプリを開き直してください。\n\n"
                         f"{kind.__name__}: {error}")
        finally:
            showing = False

    sys.excepthook = hook
