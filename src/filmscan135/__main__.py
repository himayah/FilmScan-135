"""画面のアプリの入口。python -m filmscan135 か、filmscan135.exe。

コンソールなし(pythonw)で動くので、起動の失敗は必ずメッセージボックスで知らせる(設計書9章)。
子プロセスもこのファイルを読み込むので、画面のライブラリは main の中で読み込む。
"""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys

_LAUNCHER = "起動.command" if sys.platform == "darwin" else "起動.bat"


def _tell(text: str) -> None:
    """PySide6 がなくても出せる知らせ"""
    title = "filmscan135 を起動できません"
    if sys.platform == "darwin":  # 文言は引数で渡す。スクリプトに埋め込むと、引用符などで壊れる
        subprocess.run(["/usr/bin/osascript", "-e", "on run argv", "-e",
                        "display alert (item 1 of argv) message (item 2 of argv) as critical", "-e", "end run", title, text],
                       check=False, stdout=subprocess.DEVNULL)
    else:
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)


def main() -> int:
    try:
        from .app.logs import start_log

        start_log()
        from .gui.app import run

        return run(sys.argv)
    except ImportError as ex:
        logging.getLogger(__name__).exception("ライブラリを読み込めない")
        _tell(f"必要なライブラリを読み込めませんでした。\n「{_LAUNCHER}」から起動し直してください。\n\n{ex}")
        return 1
    except Exception as ex:
        logging.getLogger(__name__).exception("起動に失敗")
        _tell(f"{type(ex).__name__}: {ex}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
