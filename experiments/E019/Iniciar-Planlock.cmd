@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "DATA=%~dp0..\..\..\Planlock-datos\E019"
if exist "%~dp0..\data\inventory.json" set "DATA=%~dp0..\data"
set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
if not exist "%DATA%\engine\llama-server.exe" (
  echo No se ha encontrado el motor local. Consulta README.md.
  pause
  exit /b 1
)
echo Planlock - Inferencia local
echo 1. Qwen2.5 Coder 32B
echo 2. GPT-OSS 20B automatico
echo 3. GPT-OSS 20B con cache de GPU, RAM y NVMe
echo 4. Salir
choice /c 1234 /n /m "Elige un numero [1-4] "
if errorlevel 4 exit /b 0
if errorlevel 3 goto tiers
if errorlevel 2 goto oss
"%PYTHON%" "%~dp0lanzar.py" "%DATA%"
goto end
:oss
"%PYTHON%" "%~dp0lanzar.py" "%DATA%" --modelo gpt20
goto end
:tiers
"%PYTHON%" "%~dp0lanzar.py" "%DATA%" --modelo gpt20 --memoria
:end
if errorlevel 1 pause
endlocal
