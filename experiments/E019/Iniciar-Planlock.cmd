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
echo 4. GPT-OSS 120B con GPU, RAM y NVMe
echo 5. Salir
choice /c 12345 /n /m "Elige un numero [1-5] "
if errorlevel 5 exit /b 0
if errorlevel 4 goto large
if errorlevel 3 goto tiers
if errorlevel 2 goto oss
"%PYTHON%" "%~dp0lanzar.py" "%DATA%"
goto end
:oss
"%PYTHON%" "%~dp0lanzar.py" "%DATA%" --modelo gpt20
goto end
:tiers
"%PYTHON%" "%~dp0lanzar.py" "%DATA%" --modelo gpt20 --memoria
goto end
:large
"%PYTHON%" "%~dp0lanzar.py" "%DATA%" --modelo gpt120
:end
if errorlevel 1 pause
endlocal
