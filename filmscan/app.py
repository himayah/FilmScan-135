"""エントリーポイント（詳細設計書 3.3節）。"""

from __future__ import annotations

import logging
import sys
import traceback

import cv2
from PySide6.QtWidgets import QApplication, QMessageBox

from filmscan.app_logic.app_settings_repository import AppSettingsRepository
from filmscan.app_logic.project import ProjectController
from filmscan.gui.main_window import MainWindow
from filmscan.logging_setup import setup_logging
from filmscan.platform.windows_service import WindowsPlatformService

logger = logging.getLogger(__name__)

_main_window = None  # 9.6節のグローバル例外ハンドラからQMessageBoxの親として参照するため保持する


def _global_excepthook(exc_type, exc_value, exc_traceback) -> None:
    """9.6節：未処理例外へのグローバルハンドラ。"""
    logger.error(
        "未処理の例外が発生しました:\n%s",
        "".join(traceback.format_exception(exc_type, exc_value, exc_traceback)),
    )
    QMessageBox.critical(
        _main_window,
        "予期しないエラー",
        "予期しないエラーが発生しました。ログを確認してください。",
    )


def main() -> int:
    global _main_window

    # 実装時に確認された制約：OpenCVの内部スレッドプールは、QThreadPool（6.5節）の
    # ワーカースレッド上から呼び出すとデッドロックすることがある。imaging層の全関数は
    # バックグラウンドスレッドから呼ばれるため、OpenCV自身のマルチスレッド化を無効化する。
    cv2.setNumThreads(1)

    platform_service = WindowsPlatformService()
    setup_logging(platform_service)

    app_settings = AppSettingsRepository(platform_service).load()

    app = QApplication(sys.argv)

    sys.excepthook = _global_excepthook

    project_controller = ProjectController(platform_service)

    _main_window = MainWindow(project_controller, app_settings, platform_service)
    _main_window.show()

    app.aboutToQuit.connect(_main_window.save_app_settings_on_quit)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
