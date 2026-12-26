@echo off
setlocal
rem SPDX-License-Identifier: GPL-3.0-or-later
rem Usage: build.cmd [output_directory] from a VS 2022/2026 x64 prompt.
where cl.exe >nul 2>&1
if errorlevel 1 (
    for /f "usebackq tokens=*" %%V in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%V"
)
if defined VSDIR call "%VSDIR%\Common7\Tools\VsDevCmd.bat" -no_logo -arch=x64 -host_arch=x64
if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" (
    echo Run this script from an x64 Native Tools prompt.
    exit /b 1
)
set "OUT=%~1"
if not defined OUT set "OUT=%~dp0"
if not exist "%OUT%" mkdir "%OUT%"
set "OBJ=%TEMP%\AC9_performance_build"
if not exist "%OBJ%" mkdir "%OBJ%"
pushd "%OBJ%" || exit /b 1
cl /nologo /utf-8 /std:c17 /O2 /W4 /WX /fp:precise /MT /LD "%~dp0perf.c" /link /INCREMENTAL:NO /OPT:REF /OPT:ICF /DYNAMICBASE /NXCOMPAT /IMPLIB:ac9_perf_1.lib /OUT:"%OUT%\ac9_perf_1.dll"
set "CODE=%ERRORLEVEL%"
popd
exit /b %CODE%

