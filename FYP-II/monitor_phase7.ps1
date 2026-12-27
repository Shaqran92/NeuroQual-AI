param([int]$ResidualId,[int]$MobileId)
Set-Location -LiteralPath $PSScriptRoot
$ErrorActionPreference='Stop'
$previous=0
do {
    $workers=Get-Process -Id $ResidualId,$MobileId -ErrorAction SilentlyContinue
    $done=@(Get-ChildItem runs/phase7/*/complete.json).Count
    if($done -gt $previous){
        python src/p7_report.py
        if($LASTEXITCODE -eq 0){$previous=$done}
    }
    if($workers){Start-Sleep -Seconds 45}
} while($workers)
