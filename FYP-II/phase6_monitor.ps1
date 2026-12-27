param([int]$WorkerId)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$previous = ''
do {
    $alive = Get-Process -Id $WorkerId -ErrorAction SilentlyContinue
    $stamp = (Get-Item -LiteralPath 'runs/phase6/status.json').LastWriteTimeUtc.Ticks
    if ($stamp -ne $previous -or !$alive) {
        python src/p6_progress.py
        if ($LASTEXITCODE -ne 0) {throw 'Progress report failed'}
        $previous = $stamp
    }
    if ($alive) { Start-Sleep -Seconds 20 }
} while ($alive)
