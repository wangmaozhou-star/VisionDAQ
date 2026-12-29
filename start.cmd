@echo off
setlocal
cd /d "%~dp0"
if exist ".deps" set "PYTHONPATH=%CD%\.deps;%PYTHONPATH%"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" app.py
) else if exist "D:\python\python.exe" (
  "D:\python\python.exe" app.py
) else (
  python app.py
)
if errorlevel 1 pause
