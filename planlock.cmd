@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONPATH=%~dp0"
set "PYEXE=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%PYEXE%" goto bundled
where py.exe >nul 2>nul
if not errorlevel 1 goto launcher
python -m planlock %*
exit /b %errorlevel%
:launcher
py -3 -m planlock %*
exit /b %errorlevel%
:bundled
"%PYEXE%" -P -m planlock %*
exit /b %errorlevel%
