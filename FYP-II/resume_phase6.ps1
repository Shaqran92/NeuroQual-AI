$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = 'runs/phase6'
if (Test-Path -LiteralPath "$root/pause.flag") {throw 'Pause requested. Rename pause.flag before resuming.'}
if (Test-Path -LiteralPath "$root/status.json") {
    $state = Get-Content "$root/status.json" -Raw | ConvertFrom-Json
    if ($state.stage -eq 'complete') {throw 'All runs already completed.'}
    if (Get-Process -Id $state.pid -ErrorAction SilentlyContinue) {throw 'Worker PID still active. Check progress.md.'}
}
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$worker=Start-Process -FilePath (Get-Command python).Source -ArgumentList '-u','src/p6_train.py' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput "$root/train_$stamp.log" -RedirectStandardError "$root/errors_$stamp.log" -PassThru
do {
    Start-Sleep -Seconds 2
    if ($worker.HasExited) { throw "Check $root/errors_$stamp.log" }
    $current=Get-Content "$root/status.json" -Raw | ConvertFrom-Json
} until (($current.pid -eq $worker.Id) -and ($current.stage -ne 'verifying'))
Start-Process -FilePath (Get-Process -Id $PID).Path -ArgumentList '-NoProfile','-File','phase6_monitor.ps1','-WorkerId',$worker.Id -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardError "$root/report_errors_$stamp.log"
Write-Output "Phase 6 started with PID $($worker.Id)"
