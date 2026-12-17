@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Existing OceanGuard virtual environment not found. Run start_windows.bat first.
 pause
 exit /b 1
)
.venv\Scripts\python.exe -u train_expanded.py
if errorlevel 1 echo Training failed. Read the error above.
pause
