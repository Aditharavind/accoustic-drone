@echo off
setlocal EnableExtensions DisableDelayedExpansion
title SkyEar360 - Local Windows app
pushd "%~dp0" || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
set "PYTHONWARNINGS=ignore"
if not exist "runtime\python.exe" goto missing
if not exist "start.py" goto missing
echo SkyEar 8 Hybrid - Local CPU detection
echo Keep this console open while using the app.
echo The monitor will open at http://127.0.0.1:7864
"runtime\python.exe" -B -u "start.py" %1
if errorlevel 1 goto failed
popd
exit /b 0

:missing
echo Extract the entire Windows zip into a writable folder first.
:failed
echo SkyEar could not start. See README_WINDOWS.txt in this folder.
pause
popd
exit /b 1
