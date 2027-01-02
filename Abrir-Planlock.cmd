@echo off
setlocal
set "PATH=%~dp0;%PATH%"
cd /d "%~dp0"
echo Planlock - Consola local
echo Ejemplos:
echo   planlock gpt-oss:20b
echo   planlock gpt-oss:120b
echo   planlock qwen2.5-coder:14b
echo   planlock --list
echo   planlock recommend --coding
echo   planlock doctor
echo.
echo Escribe exit para cerrar esta ventana.
"%ComSpec%" /d /k
