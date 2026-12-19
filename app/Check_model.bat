@echo off
setlocal
call "%~dp0SkyEar360.bat" --check
if errorlevel 1 exit /b 1
pause
