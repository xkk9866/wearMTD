# Full external experiments: CASE (30-subject LOSO) + SWELL (full HRV, CV + HR-shift).
# Run from repo root. Uses GPU0 for CASE and GPU1 for SWELL in parallel where possible.
# SWELL shift runs after SWELL CV finishes on GPU1 (same process chain).

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

$ts = Get-Date -Format "yyyyMMdd_HHmmss"

# CASE: all tasks, 30 subjects, 3 seeds, full method stack
$caseLog = "logs/case_full_$ts.log"
$caseErr = "logs/case_full_$ts.err"
Write-Host "Starting CASE full LOSO -> $caseLog (cuda:0)"
Start-Process -FilePath "python" -WorkingDirectory $Root -ArgumentList @(
    "experiments/case_external.py",
    "--device", "cuda:0",
    "--task", "arousal_bin", "valence_bin", "affect_3",
    "--seeds", "0", "1", "2",
    "--max_subjects", "30",
    "--methods", "logreg", "xgb", "mlp", "mtd_mean", "mtd_full"
) -RedirectStandardOutput $caseLog -RedirectStandardError $caseErr -NoNewWindow

# SWELL: full rows (no subsampling), 5-fold CV then HR-shift; GPU1
$swellLog = "logs/swell_full_$ts.log"
$swellErr = "logs/swell_full_$ts.err"
$swellScript = @"
Set-Location '$Root'
`$env:KMP_DUPLICATE_LIB_OK='TRUE'
Write-Host '=== SWELL stratified 5-CV (full data) ==='
python experiments/swell_external.py --device cuda:1 --mode cv --n_folds 5 --max_rows 0 --seeds 0 1 2 --methods logreg xgb mlp mtd_mean mtd_full --out results/swell_external/swell_full_cv.json
Write-Host '=== SWELL HR covariate shift ==='
python experiments/swell_external.py --device cuda:1 --mode shift --max_rows 0 --seeds 0 1 2 --methods logreg xgb mlp mtd_mean mtd_full --out results/swell_external/swell_full_shift.json
"@
$swellScript | Set-Content -Encoding UTF8 "logs/_run_swell_chain_$ts.ps1"
Start-Process -FilePath "powershell.exe" -WorkingDirectory $Root -ArgumentList @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "logs/_run_swell_chain_$ts.ps1"
) -RedirectStandardOutput $swellLog -RedirectStandardError $swellErr -NoNewWindow

Write-Host "CASE PID spawned; SWELL chain PID spawned. Monitor logs in logs/"
