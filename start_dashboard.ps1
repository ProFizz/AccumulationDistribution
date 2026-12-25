param(
    [string]$Date = "",
    [switch]$SkipFetch
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
if (-not (Test-Path $VenvActivate)) {
    Write-Error "Virtual environment not found at $VenvActivate. Create it first with: python -m venv .venv"
    exit 1
}

Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& $VenvActivate

if (-not $SkipFetch) {
    $DailyScript = Join-Path $ProjectRoot "scripts\run_daily.py"
    if ($Date) {
        Write-Host "Fetching NSE EOD + Delivery data for $Date..." -ForegroundColor Cyan
        python $DailyScript --date $Date
    } else {
        Write-Host "Syncing NSE EOD + Delivery data up to today..." -ForegroundColor Cyan
        python $DailyScript
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Data sync exited with code $LASTEXITCODE. Launching dashboard with existing data..."
    } else {
        Write-Host "Syncing updated data snapshot to GitHub 'data' branch..." -ForegroundColor Cyan
        & (Join-Path $ProjectRoot "scripts\push_data.ps1") -SkipFetch
    }
}

Write-Host "Starting Streamlit dashboard on http://localhost:8501/ ..." -ForegroundColor Green
python -m streamlit run (Join-Path $ProjectRoot "src\dashboard\app.py") --server.port 8501
