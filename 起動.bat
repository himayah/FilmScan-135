@echo off
chcp 65001 >nul
rem 35mmフィルム画像デジタル化アプリケーション 起動用バッチファイル
rem 【注】このファイルはUTF-8で保存されている。ダブルクリック実行時にcmd.exeが
rem 既定で開くコードページ（Shift-JIS等）とUTF-8が一致しないと、日本語を含む行の
rem バッチ構文自体が文字化けで壊れて動作しなくなるため、上のchcp 65001で強制的に
rem UTF-8へ切り替える。このrem行自体がASCII文字のみなのは、chcp実行前はどの
rem コードページでも安全に解釈できるようにするため。
rem - 初回起動時のみ、仮想環境(.venv)の作成と依存ライブラリのインストールを自動で行います。
rem - 2回目以降の起動は、このファイルをダブルクリックするだけで数秒でアプリが起動します。
rem - アプリ(GUI)の起動後、この黒いウィンドウは自動的に閉じます。

setlocal
cd /d "%~dp0"

set "VENV_DIR=.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VENV_PYW=%VENV_DIR%\Scripts\pythonw.exe"

if exist "%VENV_PY%" goto :launch

echo ============================================================
echo  初回起動の準備をしています。少々お待ちください。
echo  （仮想環境の作成と必要なライブラリのインストールを行います。
echo    インターネット環境によっては数分かかる場合があります）
echo ============================================================

where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo [エラー] Pythonが見つかりませんでした。
    echo Python 3.11以降をインストールし、インストール時に
    echo 「Add python.exe to PATH」にチェックを入れてから、
    echo もう一度このファイルをダブルクリックしてください。
    echo.
    pause
    exit /b 1
)

python -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo.
    echo [エラー] 仮想環境の作成に失敗しました。
    pause
    exit /b 1
)

"%VENV_PY%" -m pip install --upgrade pip
"%VENV_PY%" -m pip install -e .
if errorlevel 1 (
    echo.
    echo [エラー] 必要なライブラリのインストールに失敗しました。
    echo インターネット接続を確認し、もう一度お試しください。
    echo.
    pause
    exit /b 1
)

echo.
echo 準備が完了しました。アプリケーションを起動します。

:launch
start "" "%VENV_PYW%" -m filmscan
exit
