@echo off
setlocal
cd /d "%~dp0"
title StockScribe - Restart
powershell.exe -NoProfile -File "%~dp0deploy\restart_windows.ps1"
if errorlevel 1 (
  echo Restart stopped. Please keep the message above.
  pause
  exit /b 1
)
call "%~dp02-Start-GPU.bat"
