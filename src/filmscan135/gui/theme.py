"""配色と見た目(GUI設計書5.4)。背景に色味を付けない。白黒写真の明るさの判断を邪魔しないため。"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from ..app.roll_session import Category

BACK, PANEL, RAISED, LINE, CANVAS = "#1c1c1c", "#262626", "#333333", "#3d3d3d", "#121212"
TEXT, SUB, FAINT = "#e6e6e6", "#a3a3a3", "#777777"
SELECTED, FOCUS = "#3a4a5c", "#7fb0e0"
WARN, ESTIMATED, OK, MANUAL = "#f0a53a", "#d9cf7a", "#7cc7a0", "#8fbdf0"

# 区分の色と記号。色だけでは区別しない
MARKS: dict[Category, tuple[str, str]] = {
    Category.ANALYZING: (SUB, ""),
    Category.NOT_ANALYZED: (SUB, ""),
    Category.EXCLUDED: (FAINT, "×"),
    Category.APPROVED: (OK, "✓"),
    Category.REVIEW: (WARN, "!"),
    Category.MANUAL: (MANUAL, "✎"),
    Category.ESTIMATED: (ESTIMATED, "~"),
    Category.AUTO: (SUB, ""),
}

_ICONS = (Path(__file__).parent / "icons").as_posix()

_FONTS = "'Hiragino Sans'" if sys.platform == "darwin" else "'Yu Gothic UI','Meiryo UI'"

STYLE = f"""
* {{ font-family:{_FONTS}; font-size:13px; color:{TEXT}; }}
QMainWindow,QDialog,QWidget#root {{ background:{BACK}; }}
QMenuBar,QMenu,QStatusBar {{ background:{PANEL}; }}
QMenuBar::item:selected,QMenu::item:selected {{ background:{SELECTED}; }}
QMenu::item:disabled {{ color:{FAINT}; }}
QWidget#bar,QWidget#side,QWidget#left {{ background:{PANEL}; }}
QWidget#notice {{ background:#3a3020; }}
QPushButton {{ background:{RAISED}; border:1px solid {LINE}; border-radius:4px; padding:6px 12px; }}
QPushButton:hover {{ background:#404040; }}
QPushButton:pressed {{ background:#2b2b2b; }}
QPushButton:disabled {{ color:{FAINT}; }}
QPushButton:focus,QComboBox:focus,QSlider:focus,QListWidget:focus {{ border:1px solid {FOCUS}; }}
QPushButton#primary {{ background:#d8d8d8; color:#161616; border:none; font-weight:600; }}
QPushButton#primary:hover {{ background:#f2f2f2; }}
QPushButton#primary:disabled {{ background:{RAISED}; color:{FAINT}; }}
QPushButton#tab {{ border:none; border-radius:0; background:transparent; padding:10px 16px; color:{SUB}; }}
QPushButton#tab:checked {{ color:{TEXT}; border-bottom:2px solid {TEXT}; font-weight:600; }}
QPushButton#tab:disabled {{ color:#555555; }}
QPushButton#small {{ padding:3px 10px; }}
QComboBox {{ background:{RAISED}; border:1px solid {LINE}; border-radius:4px; padding:5px 8px; }}
QComboBox::drop-down {{ border:0; width:22px; }}
QComboBox::down-arrow {{ image:url("{_ICONS}/down.svg"); width:16px; height:16px; }}
QComboBox QAbstractItemView {{ background:{RAISED}; selection-background-color:{SELECTED}; }}
QListWidget {{ background:{BACK}; border:1px solid transparent; outline:0; }}
QLabel#heading {{ font-weight:600; font-size:14px; }}
QLabel#sub {{ color:{SUB}; }}
QLabel#name {{ font-size:17px; font-weight:600; }}
QLabel#sub:disabled,QLabel:disabled,QCheckBox:disabled {{ color:{FAINT}; }}
QSplitter::handle {{ background:{LINE}; }}
QSplitter::handle:horizontal {{ width:1px; }}
QSplitter::handle:vertical {{ height:1px; }}
QSlider::groove:horizontal {{ height:3px; background:#555555; border-radius:1px; }}
QSlider::handle:horizontal {{ width:14px; height:14px; margin:-6px 0; border-radius:7px; background:#d0d0d0; }}
QSlider::handle:horizontal:disabled {{ background:#666666; }}
QCheckBox {{ spacing:7px; }}
QCheckBox::indicator {{ width:16px; height:16px; image:url("{_ICONS}/off.svg"); }}
QCheckBox::indicator:checked {{ image:url("{_ICONS}/on.svg"); }}
QScrollBar:vertical {{ background:transparent; width:10px; }}
QScrollBar::handle:vertical {{ background:#555555; border-radius:5px; min-height:30px; }}
QScrollBar::add-line,QScrollBar::sub-line {{ height:0; }}
QProgressBar {{ border:0; background:{RAISED}; }}
QProgressBar::chunk {{ background:{FOCUS}; }}
QToolTip {{ background:#111111; color:{TEXT}; border:1px solid {LINE}; }}
QMessageBox,QDialogButtonBox {{ button-layout:1; }}  /* 実行するボタンを右に。書き出しの画面と同じ */
"""
if sys.platform == "darwin":  # 枠のないボタンにも、Tab で移ったときの枠を付ける。Windows の見た目は変えない。枠の分だけ余白を減らし、大きさを保つ
    STYLE += f"""
QPushButton#tab:focus {{ border:1px solid {FOCUS}; padding:9px 15px; }}
QPushButton#tab:checked:focus {{ border-bottom:2px solid {TEXT}; padding:9px 15px 10px 15px; }}
QPushButton#primary:focus {{ border:2px solid {FOCUS}; padding:4px 10px; }}
"""


def dress(app: QApplication) -> None:
    app.setStyle("Fusion")
    if sys.platform == "darwin":  # タイトルバーと、フォルダを選ぶ画面も暗くする
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    app.styleHints().setTabFocusBehavior(Qt.TabFocusBehavior.TabFocusAllControls)  # Mac の初期設定では、ボタンやスライダーに Tab で移れない
    p, role = QPalette(), QPalette.ColorRole
    for r, color in ((role.Window, PANEL), (role.Base, "#151515"), (role.Button, RAISED), (role.Text, TEXT),
                     (role.WindowText, TEXT), (role.ButtonText, TEXT), (role.Highlight, SELECTED),
                     (role.HighlightedText, TEXT), (role.Link, MANUAL)):
        p.setColor(r, QColor(color))
    app.setPalette(p)
    app.setStyleSheet(STYLE)
