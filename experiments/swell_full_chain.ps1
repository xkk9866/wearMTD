# Run SWELL-HRV full-data experiments: 5-fold CV then HR covariate shift.
# Usage: .\experiments\swell_full_chain.ps1 [-Device cuda:1]
param([string]$Device = "cuda:1")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
New-Item -ItemType Directory -Force -Path "results/swell_external","logs" | Out-Null

Write-Host "=== SWELL CV (full rows) ==="
python experiments/swell_external.py --device $Device --mode cv --n_folds 5 --max_rows 0 --seeds 0 1 2 --methods logreg xgb mlp mtd_mean mtd_full --out results/swell_external/swell_full_cv.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== SWELL HR shift ==="
python experiments/swell_external.py --device $Device --mode shift --max_rows 0 --seeds 0 1 2 --methods logreg xgb mlp mtd_mean mtd_full --out results/swell_external/swell_full_shift.json
exit $LASTEXITCODE
