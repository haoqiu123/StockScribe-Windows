# Invoked explicitly by the user through 3-Restart-GPU.bat.
# Stop only this project's idle StockScribe service; never kill by process name.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$expectedPython = Join-Path $projectRoot '.venv-gpu\Scripts\python.exe'
$listeners = @(Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)
if ($listeners.Count -eq 0) { exit 0 }
$owners = @($listeners | Select-Object -ExpandProperty OwningProcess -Unique)
if ($owners.Count -ne 1 -or @($listeners | Where-Object LocalAddress -ne '127.0.0.1').Count) {
    throw 'Port 8000 is not the expected loopback-only service. Nothing was stopped.'
}
$health = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 5
if ($health.service -ne 'StockScribe CN' -or $health.status -ne 'ok') {
    throw 'Port 8000 is not a healthy StockScribe service. Nothing was stopped.'
}
$running = (Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/tasks' -TimeoutSec 5).tasks |
    Where-Object { $_.status -notin @('completed', 'failed') }
if ($running) { throw 'A subtitle task is still running. Wait for it to finish before restarting.' }
$service = Get-CimInstance Win32_Process -Filter "ProcessId=$($owners[0])"
$parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($service.ParentProcessId)"
if ($service.CommandLine -notmatch 'deploy[\\/]windows_gpu\.py' -or
    ($service.ExecutablePath -ne $expectedPython -and $parent.ExecutablePath -ne $expectedPython)) {
    throw 'The process does not belong to this project. Nothing was stopped.'
}
Write-Host 'Restarting this project; saved tasks and YouTube connection will be kept.'
Stop-Process -Id $service.ProcessId -ErrorAction Stop
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    if (-not (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)) { exit 0 }
    Start-Sleep -Milliseconds 100
}
throw 'Port 8000 did not close. Nothing else was stopped.'
