@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "DATA=%~dp0..\..\..\Planlock-datos"
set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" "%~dp0chat21.py" "%DATA%"
if errorlevel 1 (
    pause
    exit /b 1
)
endlocal
