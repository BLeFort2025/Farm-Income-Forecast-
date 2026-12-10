# Check Statistics Canada & OMAFA for newer data releases and optionally sync automatically.
param(
    [switch]$Update,
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = "$Root\.venv\Scripts\python.exe"

Push-Location $Root
try {
    if ($Force) {
        & $Py -m pipeline.sync --force
    } elseif ($Update) {
        & $Py -m pipeline.sync --update
    } else {
        $json = & $Py -m pipeline.sync --check
        $code = $LASTEXITCODE
        $json | Set-Content "$Root\data\last_update_check.json" -Encoding UTF8
        Write-Output $json
        if ($code -eq 2) {
            Write-Host "`n[ALERT] Newer Statistics Canada or OMAFA farm income releases are available! Run: .\scripts\sync_data.ps1 -Update" -ForegroundColor Yellow
        } else {
            Write-Host "`nAll tracked Statistics Canada and OMAFA datasets are up to date." -ForegroundColor Green
        }
    }
} finally {
    Pop-Location
}
