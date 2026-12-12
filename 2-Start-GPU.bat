@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title StockScribe - RTX 4090 - large-v3
if not exist ".venv-gpu\Scripts\python.exe" (
  echo Run 1-Install-GPU.bat first.
  pause
  exit /b 1
)
".venv-gpu\Scripts\python.exe" deploy\windows_gpu.py
if errorlevel 1 (
  echo.
  echo Startup failed. Please keep this error for troubleshooting.
  pause
)
