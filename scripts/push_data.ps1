param(
    [switch]$SkipFetch
)

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

$PythonBin = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonBin)) {
    $PythonBin = "python"
}

if (-not $SkipFetch) {
    Write-Host "Running daily NSE sync..." -ForegroundColor Cyan
    & $PythonBin (Join-Path $ProjectRoot "scripts\run_daily.py")
}

$WorktreeDir = Join-Path $env:TEMP "nse_ad_data_worktree"
if (Test-Path $WorktreeDir) {
    Remove-Item -Recurse -Force $WorktreeDir
}
git worktree prune

$hasRemoteData = $false
git ls-remote --exit-code --heads origin data *> $null
if ($LASTEXITCODE -eq 0) {
    $hasRemoteData = $true
}

if ($hasRemoteData) {
    git fetch origin data
    git worktree add -B data $WorktreeDir origin/data
} else {
    git worktree add --orphan -b data $WorktreeDir
    Push-Location $WorktreeDir
    git reset
    Pop-Location
}

$TargetData = Join-Path $WorktreeDir "data"
New-Item -ItemType Directory -Path $TargetData -Force | Out-Null
if (Test-Path (Join-Path $ProjectRoot "data\processed")) {
    Copy-Item -Path (Join-Path $ProjectRoot "data\processed") -Destination $TargetData -Recurse -Force
}
if (Test-Path (Join-Path $ProjectRoot "data\reference")) {
    Copy-Item -Path (Join-Path $ProjectRoot "data\reference") -Destination $TargetData -Recurse -Force
}

Push-Location $WorktreeDir
git add -f data/processed data/reference
git diff --cached --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "No new data changes to push." -ForegroundColor Yellow
} else {
    $dt = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd")
    git commit -m "Update NSE EOD data ($dt)"
    git push origin data
}
Pop-Location

git worktree remove --force $WorktreeDir 2>$null
if (Test-Path $WorktreeDir) {
    Remove-Item -Recurse -Force $WorktreeDir
}
git worktree prune
