@echo off
setlocal
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "PATH=%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cd /d "%~dp0"
for %%d in (ggml ggml-base) do (
    lib /nologo /machine:x64 /def:%%d.def /out:%%d.lib
    if errorlevel 1 exit /b 1
)
cmake -S . -B ..\build -G Ninja -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
pushd ..
cl /nologo /O2 /EHsc /std:c++17 /utf-8 /I. "%PLCODE%\replay21.cpp" /Fe:replay.exe
if errorlevel 1 exit /b 1
popd
cmake --build ..\build --parallel 6 --target llama
exit /b %errorlevel%
