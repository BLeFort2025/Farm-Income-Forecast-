# Start the Canadian Farm Income Explorer (FastAPI backend + React frontend)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "Starting Canadian Farm Income Explorer..." -ForegroundColor Cyan
Write-Host "Backend API:  http://127.0.0.1:8000" -ForegroundColor Gray
Write-Host "Frontend UI:  http://localhost:5173" -ForegroundColor Gray

$backendJob = Start-Process -FilePath "$Root\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root -PassThru -NoNewWindow

try {
    Push-Location "$Root\frontend"
    npm run dev
} finally {
    Pop-Location
    if ($backendJob -and !$backendJob.HasExited) {
        Stop-Process -Id $backendJob.Id -Force -ErrorAction SilentlyContinue
    }
}
