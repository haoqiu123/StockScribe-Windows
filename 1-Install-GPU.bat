@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
title StockScribe - Windows GPU Setup
set "PYTHONUTF8=1"
set "UV_PYTHON_INSTALL_DIR=%CD%\.runtime\python"
set "UV_LINK_MODE=copy"
set "UV_NO_CONFIG=1"
set "UV_TOOL=.runtime\uv\uv.exe"
set "UV_ZIP=.runtime\uv-win64.zip"
set "UV_HASH=acd56d3aa1f34368c52f7f5d3230abdf3e17f43247c396c0096821f5219b5c6c"
set "PY=.venv-gpu\Scripts\python.exe"
if not exist "frontend\dist\index.html" (
  echo Please extract the full StockScribe ZIP before running setup.
  goto failed
)
echo StockScribe CN - Windows x64 / NVIDIA
echo First install downloads several GB including the speech model.
echo Keep this window open until the website opens.
echo.
if not exist ".runtime" mkdir ".runtime"
echo [1/5] Getting the Python installer...
if exist "%UV_TOOL%" goto prepare
curl.exe --fail --location --proto "=https" --proto-redir "=https" --retry 3 --output "%UV_ZIP%" "https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-pc-windows-msvc.zip"
if errorlevel 1 goto failed
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $zip=[IO.Path]::GetFullPath($env:UV_ZIP); $hash=[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($zip))).Replace('-',''); if ($hash -ne $env:UV_HASH) { throw 'uv checksum mismatch' }; [IO.Directory]::CreateDirectory('.runtime\uv') | Out-Null; [Reflection.Assembly]::LoadWithPartialName('System.IO.Compression.FileSystem') | Out-Null; $archive=[IO.Compression.ZipFile]::OpenRead($zip); try { [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('uv.exe'),[IO.Path]::GetFullPath($env:UV_TOOL),$true) } finally { $archive.Dispose() }"
if errorlevel 1 goto failed
:prepare
echo [2/5] Preparing a private Python 3.12 environment...
if not exist "%PY%" "%UV_TOOL%" venv --managed-python --python 3.12 --seed .venv-gpu
if errorlevel 1 goto failed
"%PY%" -c "import sys, struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8"
if errorlevel 1 goto failed
echo [3/5] Installing speech recognition, FFmpeg and GPU libraries...
"%UV_TOOL%" pip install --python "%PY%" --only-binary :all: -r requirements-windows-gpu.txt
if errorlevel 1 goto failed
"%UV_TOOL%" pip check --python "%PY%"
if errorlevel 1 goto failed
echo [4/5] Preparing the private Node.js runtime...
"%PY%" deploy\install_node.py
if errorlevel 1 goto failed
echo [5/5] Checking NVIDIA GPU and CUDA...
"%PY%" deploy\windows_gpu.py --check
if errorlevel 1 goto failed
echo Setup complete. Next time, double-click 2-Start-GPU.bat.
if /i "%~1"=="--check-only" exit /b 0
powershell.exe -NoProfile -NonInteractive -Command "$ws=New-Object -ComObject WScript.Shell; $path=Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'StockScribe Windows.lnk'; if (!(Test-Path -LiteralPath $path)) { $s=$ws.CreateShortcut($path); $s.TargetPath=Join-Path $pwd.Path '2-Start-GPU.bat'; $s.WorkingDirectory=$pwd.Path; $s.Save() }"
if errorlevel 1 echo Could not create desktop shortcut. Use 2-Start-GPU.bat.
call "2-Start-GPU.bat"
exit /b %errorlevel%

:failed
echo.
echo Setup stopped. Check the error above, the network and your NVIDIA driver.
echo Retry by opening 1-Install-GPU.bat again. No saved tasks are deleted.
if /i not "%~1"=="--check-only" pause
exit /b 1
