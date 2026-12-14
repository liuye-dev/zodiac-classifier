@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Create the environment first. See docs\demo-guide.md
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m demo --open %*
if errorlevel 1 pause
