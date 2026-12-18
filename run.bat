@echo off
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python is not installed.
  echo Install Python 3.12 or 3.14, not 3.15, from https://www.python.org/downloads/windows/
  echo and tick "Add python.exe to PATH" during setup. Then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating a private Python environment...
  python -m venv .venv
)

if not exist ".venv\installed.flag" (
  echo Installing the needed packages. This only happens the first time...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Installing the packages failed. Check the internet connection and try again.
    pause
    exit /b 1
  )
  echo done> ".venv\installed.flag"
)

".venv\Scripts\python.exe" kurdish_overlay.py
if errorlevel 1 pause
