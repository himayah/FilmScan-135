@echo off
cd /d "%~dp0"
where pythonw >nul 2>nul
if errorlevel 1 (
  echo Python が見つかりません。Python 3.11 以上を入れてください。
  pause
  exit /b 1
)
start "" pythonw "モック.py"
