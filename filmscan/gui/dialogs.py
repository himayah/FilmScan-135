"""共通ダイアログ表示ヘルパー（詳細設計書 7章・9.6節）。"""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QWidget


def show_error(parent: QWidget | None, message: str) -> None:
    QMessageBox.critical(parent, parent.tr("エラー") if parent else "エラー", message)


def show_warning(parent: QWidget | None, message: str) -> None:
    QMessageBox.warning(parent, parent.tr("警告") if parent else "警告", message)


def confirm(parent: QWidget | None, message: str) -> bool:
    result = QMessageBox.question(
        parent,
        parent.tr("確認") if parent else "確認",
        message,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
    )
    return result == QMessageBox.StandardButton.Yes
