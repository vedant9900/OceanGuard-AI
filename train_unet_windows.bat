@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run start_windows.bat first & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (pause & exit /b 1)
.venv\Scripts\python.exe train_compare.py
pause
