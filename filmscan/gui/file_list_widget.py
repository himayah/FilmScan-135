"""ファイル一覧ウィジェット（詳細設計書 7.2節）。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QListWidget, QListWidgetItem


class FileListWidget(QListWidget):
    imagePathSelected = Signal(Path)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items_by_path: dict[Path, QListWidgetItem] = {}
        self.itemSelectionChanged.connect(self._on_selection_changed)

    def add_image(self, image_path: Path, thumbnail: QIcon, processed: bool) -> None:
        label = image_path.name + (self.tr(" [処理済み]") if processed else "")
        item = QListWidgetItem(thumbnail, label)
        item.setData(Qt.ItemDataRole.UserRole, str(image_path))
        self.addItem(item)
        self._items_by_path[image_path] = item

    def mark_processed(self, image_path: Path) -> None:
        item = self._items_by_path.get(image_path)
        if item is not None:
            item.setText(image_path.name + self.tr(" [処理済み]"))

    def mark_failed(self, image_path: Path) -> None:
        item = self._items_by_path.get(image_path)
        if item is not None:
            item.setText(image_path.name + self.tr(" [読込失敗]"))

    def _on_selection_changed(self) -> None:
        items = self.selectedItems()
        if not items:
            return
        path_str = items[0].data(Qt.ItemDataRole.UserRole)
        self.imagePathSelected.emit(Path(path_str))
