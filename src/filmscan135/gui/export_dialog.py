"""書き出し(GUI設計書3.4)。選ぶ → 書き出す → 結果、を1つの画面で進める。"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QProgressBar, QStackedWidget, QVBoxLayout, QWidget

from ..app.batch import ContactSheet, ExportJob, ExportResult, ExportStatus, output_folder
from ..app.roll_session import Category
from ..core.exceptions import FilmScanError
from . import strings, theme
from .controller import Controller
from .parts import ask, button, label, row, tell

log = logging.getLogger(__name__)

CONFLICTS = (("suffix", "番号を付けて残す"), ("overwrite", "上書きする"), ("skip", "書き出さない"))


class ExportDialog(QDialog):
    wanted = Signal(object)  # その区分のコマを見る

    def __init__(self, controller: Controller, parent: QWidget | None = None):
        super().__init__(parent)
        self._controller = controller
        self._jobs: list[ExportJob] = []
        self._results: dict[str, ExportResult] = {}
        self._sheet: ContactSheet | None = None
        self.setWindowTitle("書き出し")
        self.setMinimumWidth(500)
        self._pages = QStackedWidget()
        for page in (self._choice(), self._running(), self._finished()):
            self._pages.addWidget(page)
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 20, 22, 18)
        v.addWidget(self._pages)
        controller.frames_changed.connect(self._refresh)
        self._refresh()

    # ------------------------------------------------------------ 1. 選ぶ

    def _choice(self) -> QWidget:
        c, r = self._controller, self._controller.session.roll_settings
        self.title, self.warning = label("", "name"), label("", wrap=True)
        self.include = QComboBox()
        self.include.addItems(["", "すべて書き出す"])
        self.include.currentIndexChanged.connect(self._refresh)
        self.missing, self.contains = label("", "sub", wrap=True), label("", "sub", wrap=True)
        self.contains.linkActivated.connect(lambda key: self._see(Category(key)))
        self.where = label("")
        self.where.setMinimumWidth(200)
        self.format = QComboBox()
        self.format.addItem(f"JPEG(品質 {r.jpeg_quality})", "jpeg")
        self.format.addItem(f"TIFF {r.tiff_bit_depth}bit", "tiff")
        self.format.setCurrentIndex(self.format.findData(r.output_format))
        self.format.activated.connect(lambda _: c.set_output(output_format=self.format.currentData()))
        self.conflict = QComboBox()
        for key, text in CONFLICTS:
            self.conflict.addItem(text, key)
        self.conflict.setCurrentIndex(self.conflict.findData(r.on_conflict))
        self.conflict.activated.connect(lambda _: c.set_output(on_conflict=self.conflict.currentData()))
        self.contact_sheet = QCheckBox("書き出すコマを1枚に並べた画像も作る")
        self.contact_sheet.setChecked(r.contact_sheet)
        self.contact_sheet.toggled.connect(lambda on: c.set_output(contact_sheet=on))
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(9)
        form.addRow("切り出す範囲", label("パーフォレーションまで含める" if r.include_perforation else "画像の部分だけ"))
        form.addRow("保存先", row(self.where, None, button("変更…", self._choose_folder)))
        form.addRow("形式", self.format)
        form.addRow("同じ名前があるとき", self.conflict)
        form.addRow("コンタクトシート", self.contact_sheet)
        self.review = button("要確認のコマを見る", lambda: self._see(Category.REVIEW))
        self.go = button("書き出す", self._go, "primary")
        self.go.setDefault(True)
        return _page(self.title, self.warning, self.include, self.missing, self.contains, form,
                     row(self.review, None, button("やめる", self.reject), self.go))

    def _refresh(self) -> None:
        if self._pages.currentIndex() != 0:
            return
        c, s = self._controller, self._controller.session
        self.where.setText(_shorten(output_folder(s.folder, s.roll_settings)))
        self.where.setToolTip(str(output_folder(s.folder, s.roll_settings)))
        if not s.can_export:
            self.title.setText("枠の計算が終わるのを待っています…")
            self.go.setEnabled(False)
            return
        plan = s.export_plan(include_unreviewed=self.include.currentIndex() == 1)
        self._jobs = plan.jobs
        n, counts = len(plan.unreviewed), s.counts()
        self.title.setText(f"{len(plan.jobs)}コマを書き出します" if plan.jobs else "書き出すコマがありません")
        self.go.setEnabled(bool(plan.jobs))
        for w in (self.warning, self.include):
            w.setVisible(n > 0)
        self.review.setVisible(counts[Category.REVIEW] > 0)
        self.warning.setText(f"<span style='color:{theme.WARN}'>! まだ確認していないコマが {n}コマあります。</span>"
                             "枠がずれている可能性があります。")
        self.include.setItemText(0, f"確認していない {n}コマを除いて書き出す")
        missing = [f"{text} {k}{unit}" for text, k, unit in (  # 解析していない写真に何コマあるかは、ハーフ判では分からない
            ("枠を決められないコマが", len(plan.no_frame), "コマ"), ("まだ解析していない写真が", len(s.not_analyzed), "枚")) if k]
        self.missing.setText("、".join(missing) + "あります。書き出しません。")
        self.missing.setVisible(bool(missing))
        names = {j.analysis.frame_id for j in plan.jobs}
        parts = []
        for category, text in ((Category.MANUAL, "確定していない手動調整"), (Category.ESTIMATED, "一部推定")):
            if k := sum(c.session.category(x) is category for x in names):
                parts.append(f"<a href='{category.value}'>{text} {k}コマ</a>")
        self.contains.setText("、".join(parts) + "を含みます。")
        self.contains.setVisible(bool(parts))

    def _see(self, category: Category) -> None:
        self.reject()
        self.wanted.emit(category)

    def _choose_folder(self) -> None:
        s = self._controller.session
        now = output_folder(s.folder, s.roll_settings)
        chosen = QFileDialog.getExistingDirectory(self, "保存先", str(now if now.is_dir() else s.folder))
        if chosen:
            self.set_folder(Path(chosen))

    def set_folder(self, folder: Path) -> None:
        try:
            self._controller.set_output(output_dir=folder)
        except ValueError as ex:
            tell(self, f"{ex}。\n別のフォルダを選んでください。")
        self._refresh()

    # ------------------------------------------------------------ 2. 書き出す

    def _running(self) -> QWidget:
        self.progress_text, self.progress = label("", "name"), QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.stop = button("中止", self._stop)
        return _page(self.progress_text, self.progress, None, row(None, self.stop))

    def _go(self) -> None:
        s = self._controller.session
        if s.can_export and self._jobs:
            self._results = {}
            self._sheet = ContactSheet(s.folder, self._jobs, s.roll_settings) if s.roll_settings.contact_sheet else None
            self._run(self._jobs)

    def _run(self, jobs: Sequence[ExportJob]) -> None:
        self.stop.setEnabled(True)
        self.progress.setRange(0, len(jobs))
        self._count = 0
        self._show_progress()
        self._pages.setCurrentIndex(1)
        self._controller.export(jobs, self._item, self._done, self._sheet)

    def _show_progress(self) -> None:
        self.progress.setValue(self._count)
        n = self.progress.maximum()
        self.progress_text.setText("コンタクトシートを作っています…" if self._sheet and self._count == n else
                                   f"書き出しています {self._count} / {n}")

    def _item(self, result: ExportResult) -> None:
        self._results[result.frame_id] = result
        self._count += 1
        if self.stop.isEnabled():
            self._show_progress()

    def _stop(self) -> None:
        self.stop.setEnabled(False)
        self.progress_text.setText("中止しています…")
        self._controller.stop_export()

    def _done(self, error: Exception | None) -> None:
        """子プロセスが止まったときは、結果の届いていないコマを失敗とする"""
        if error is not None:
            reason = error.user_message if isinstance(error, FilmScanError) else FilmScanError.user_message
            for j in self._jobs:
                name = j.analysis.frame_id
                self._results.setdefault(name, ExportResult(name, ExportStatus.FAILED, error=reason))
        self._show_results()

    # ------------------------------------------------------------ 3. 結果

    def _finished(self) -> QWidget:
        self.result_title, self.result_text = label("", "name"), label("", wrap=True)
        self.result_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.retry = button("失敗したものをもう一度", self._retry)
        self.open_folder = button("フォルダを開く", self._open_folder)
        self.close_button = button("閉じる", self.accept, "primary")
        return _page(self.result_title, self.result_text, None, row(self.retry, None, self.open_folder, self.close_button))

    def _with(self, status: ExportStatus) -> list[ExportResult]:
        return [r for j in self._jobs if (r := self._results.get(j.analysis.frame_id)) and r.status is status]

    def _show_results(self) -> None:
        saved, skipped, failed, cancelled = map(self._with, ExportStatus)
        self.result_title.setText(f"{len(saved)}コマを書き出しました" if saved else
                                  "書き出しを中止しました" if cancelled else "書き出したコマはありません")
        folder = self._saved_in()
        lines = [f"保存先: {_shorten(folder)}"] if folder else []  # 空白のない長い場所は折り返せず、端が切れる
        if self._sheet and self._sheet.error:
            lines.append(f"コンタクトシートを作れませんでした: {self._sheet.error}")
        elif self._sheet and self._sheet.path:
            lines.append(f"コンタクトシート: {self._sheet.path.name}")
        elif self._sheet:
            lines.append("コンタクトシートは作っていません")
        if skipped:
            lines.append(f"同じ名前のファイルがあるので、書き出さなかったコマ: {len(skipped)}コマ")
        if cancelled:
            lines.append(f"中止したので、書き出していないコマ: {len(cancelled)}コマ")
        if failed:
            lines.append(f"書き出せなかったコマ: {len(failed)}コマ")
            by_reason: dict[str, list[str]] = {}
            for r in failed:
                by_reason.setdefault(r.error or FilmScanError.user_message, []).append(self._controller.title(r.frame_id))
            lines += [f"　{reason}: {strings.some(names)}" for reason, names in by_reason.items()]
        self.result_text.setText("\n".join(lines))
        self.result_text.setToolTip(str(folder or ""))
        self.result_text.setVisible(bool(lines))
        self.retry.setVisible(bool(failed) or bool(self._sheet and self._sheet.error))
        self.open_folder.setEnabled(folder is not None)
        self._pages.setCurrentIndex(2)
        self.close_button.setDefault(True)

    def _retry(self) -> None:
        names = {r.frame_id for r in self._with(ExportStatus.FAILED)}
        for n in names:
            del self._results[n]
        self._run([j for j in self._jobs if j.analysis.frame_id in names])

    def _saved_in(self) -> Path | None:
        """書き出し先。まだできていなければ None"""
        folder = self._jobs[0].dst.parent
        return folder if folder.is_dir() else None

    def _open_folder(self) -> None:
        folder = self._saved_in()
        try:
            if sys.platform == "darwin":
                subprocess.run(["/usr/bin/open", str(folder)], check=True, capture_output=True)
            else:
                os.startfile(folder)
        except (OSError, subprocess.CalledProcessError) as ex:
            log.error("フォルダを開けない: %s", ex)
            tell(self, f"フォルダを開けませんでした。\n{folder}")

    # ------------------------------------------------------------ 閉じる

    def reject(self) -> None:
        """Esc と右上の × 。書き出している間は、中止してよいかを確かめる。閉じるのは、止まった後"""
        if not self._controller.exporting:
            super().reject()
        elif self.stop.isEnabled() and ask(self, "書き出しを中止しますか?\n書き出し終わったファイルは残ります。", "中止する", "続ける"):
            if self._controller.exporting:
                self._stop()

    def done(self, code: int) -> None:
        self._controller.frames_changed.disconnect(self._refresh)
        super().done(code)


def _page(*items) -> QWidget:
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(12)
    for x in items:
        if x is None:
            v.addStretch(1)
        elif isinstance(x, QWidget):
            v.addWidget(x)
        else:
            v.addLayout(x)
    return w


def _shorten(folder: Path) -> str:
    return str(folder) if len(folder.parts) <= 3 else os.sep.join(("…", *folder.parts[-2:]))
