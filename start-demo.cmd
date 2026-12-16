@echo off
cd /d "%~dp0"
setlocal
set "DEMO_PYTHON=.venv\Scripts\python.exe"
if exist "runtime\python.exe" set "DEMO_PYTHON=runtime\python.exe"
if not exist "%DEMO_PYTHON%" (
    echo Create the environment first. See docs\demo-guide.md
    pause
    exit /b 1
)
"%DEMO_PYTHON%" -E -s -X utf8 -m demo --open %*
if errorlevel 1 pause
