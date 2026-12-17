@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run start_windows.bat first to create the environment.
 pause
 exit /b 1
)
.venv\Scripts\python.exe ensemble.py
if errorlevel 1 echo Tuning failed; check the error above.
pause
