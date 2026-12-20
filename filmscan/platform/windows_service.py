"""Windows向けプラットフォームサービス実装（詳細設計書 8.2節）。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog

_IMAGE_FILE_FILTER = "画像ファイル (*.jpg *.jpeg *.png *.tif *.tiff *.heic *.heif)"


class WindowsPlatformService:
    def get_app_data_dir(self) -> Path:
        base = Path(os.environ.get("APPDATA", str(Path.home())))
        path = base / "FilmScan135"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_log_dir(self) -> Path:
        path = self.get_app_data_dir() / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def show_open_file_dialog(self, parent, multiple: bool) -> list[Path]:
        if multiple:
            paths, _ = QFileDialog.getOpenFileNames(
                parent, parent.tr("画像を開く"), "", _IMAGE_FILE_FILTER
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                parent, parent.tr("画像を開く"), "", _IMAGE_FILE_FILTER
            )
            paths = [path] if path else []
        return [Path(p) for p in paths if p]

    def show_folder_dialog(self, parent) -> Optional[Path]:
        path = QFileDialog.getExistingDirectory(parent, parent.tr("フォルダを選択"))
        return Path(path) if path else None
