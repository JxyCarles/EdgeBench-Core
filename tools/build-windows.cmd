@echo off
setlocal
call "%EB_VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "cmakebin=%EB_VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake"
"%cmakebin%\CMake\bin\cmake.exe" -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_MAKE_PROGRAM=%cmakebin%\Ninja\ninja.exe"
if errorlevel 1 exit /b 1
"%cmakebin%\CMake\bin\cmake.exe" --build build --config Release
if errorlevel 1 exit /b 1
