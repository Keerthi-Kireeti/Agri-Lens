param([switch]$Train)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    python -m venv .venv
    $python = Join-Path $root '.venv\Scripts\python.exe'
    & $python -m pip install --upgrade pip
    & $python -m pip install -r requirements.txt
}

if ($Train -or -not (Test-Path -LiteralPath (Join-Path $root 'models\agri_fusion.joblib'))) {
    & $python -m ml.train
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
