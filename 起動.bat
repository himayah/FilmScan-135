@echo off
chcp 65001 >nul
rem filmscan135 launcher. This file is UTF-8 with CRLF. Keep comments in ASCII, because
rem cmd.exe reads the lines before chcp in the default code page.
rem First run, and after requirements.lock has changed: installs the libraries into .venv.
rem Other runs: starts at once.
rem The console window closes as soon as the app has started.

setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

rem The setup copies requirements.lock into .venv as its last step. The same contents there tell
rem that the setup is complete and the libraries are the versions this app needs.
fc /b requirements.lock .venv\requirements.lock >nul 2>nul
if not errorlevel 1 goto :launch

echo ============================================================
echo  準備をしています(初回と、アプリの更新の後だけ)。数分かかることがあります。
echo  必要なライブラリを、インターネットから入れています。
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 goto :no_python
rem The pinned numpy and PySide6 support Python 3.12 to 3.14 only.
python -c "import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 14))"
if errorlevel 1 goto :no_python

rem Windows limits a path to 260 characters, and PySide6 has files 151 characters deep.
python -c "import os, sys; sys.exit(len(os.getcwd()) > 80)"
if errorlevel 1 goto :too_deep

if not exist "%PY%" python -m venv .venv
if not exist "%PY%" goto :failed
"%PY%" -m pip install --disable-pip-version-check -r requirements.lock
if errorlevel 1 goto :failed
"%PY%" -m pip install --disable-pip-version-check -e .
if errorlevel 1 goto :failed
copy /y requirements.lock .venv\requirements.lock >nul
if errorlevel 1 goto :failed

:launch
rem pip has recorded the absolute path of src, which is wrong after this folder is moved or renamed.
rem pythonw would then end without any message.
set "PYTHONPATH=%~dp0src"
start "" ".venv\Scripts\pythonw.exe" -m filmscan135 %*
exit

:no_python
echo [エラー] このアプリで使える Python(3.12、3.13、3.14)が見つかりませんでした。
echo 3.15 以降は新しすぎて、必要なライブラリがまだ対応していないので使えません。
echo https://www.python.org/downloads/windows/ から Python 3.14 を入れてください。
echo 入れるときに「Add python.exe to PATH」にチェックを入れてから、
echo もう一度このファイルをダブルクリックしてください。
echo.
pause
exit /b 1

:too_deep
echo [エラー] このフォルダの場所が深すぎて、ライブラリを入れられません。
echo C:\filmscan135 のような浅い場所にフォルダごと移してから、
echo もう一度ダブルクリックしてください。
echo.
pause
exit /b 1

:failed
echo.
echo [エラー] 準備に失敗しました。上に出ている理由を確かめてください。
echo インターネットにつながっているかを確かめて、もう一度ダブルクリックしてください。
echo.
pause
exit /b 1
