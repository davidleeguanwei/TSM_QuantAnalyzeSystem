# Scheduled wrapper for IBKR Paper Trading Automated Rebalancer
# Invoked by Windows Task Scheduler (Mon-Fri 22:35 Asia/Taipei)

$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -Path $ProjectRoot

$LogDir = Join-Path $ProjectRoot "logs\ibkr_paper_rebalance_logs"
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

$MonthTag = Get-Date -Format "yyyy-MM"
$LogFile = Join-Path $LogDir "ibkr_paper_rebalance_$MonthTag.log"
$Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Add-Content -Path $LogFile -Encoding UTF8 -Value "`n==================== [$Timestamp] START ===================="
& "C:\Python314\python.exe" "scripts\ibkr_paper_rebalance.py" --execute --port 4002 --monthly-twd 330000 --dca-split-ratio 0.5 --dca-ticker SPY --cash-sweep-ticker SGOV --use-composite-gate --composite-threshold 65 2>&1 | Out-File -FilePath $LogFile -Append -Encoding UTF8
$ExitCode = $LASTEXITCODE
$EndTimestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $LogFile -Encoding UTF8 -Value "==================== [$EndTimestamp] END (ExitCode=$ExitCode) ===================="

exit $ExitCode
