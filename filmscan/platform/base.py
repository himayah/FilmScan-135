"""プラットフォーム抽象化層のインターフェース（詳細設計書 8.1節）。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Protocol


class PlatformService(Protocol):
    def get_app_data_dir(self) -> Path:
        """アプリ全体設定の保存先ディレクトリ。"""
        ...

    def get_log_dir(self) -> Path:
        """ログファイルの保存先ディレクトリ。"""
        ...

    def show_open_file_dialog(self, parent, multiple: bool) -> list[Path]:
        ...

    def show_folder_dialog(self, parent) -> Optional[Path]:
        ...
