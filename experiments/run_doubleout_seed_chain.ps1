# Chain runner for one (seed, device) pair.
# Assumes PC-SSTNet teachers for the seed are already in flight or done.
# Waits for the PC-SSTNet teachers, then sequentially runs:
#   1) LPTR-light teachers (15 outer)
#   2) MTD baseline student (15 outer)
#   3) WMTD student (15 outer)
#
# Usage:
#   pwsh experiments/run_doubleout_seed_chain.ps1 -Seed 1 -Device cuda:0 -PrevPid 24200
#
param(
    [Parameter(Mandatory=$true)][int]$Seed,
    [Parameter(Mandatory=$true)][string]$Device,
    [int]$PrevPid = 0,
    [string]$LogDir = "logs"
)

$ErrorActionPreference = "Stop"

function Wait-ForPid([int]$pid_) {
    if ($pid_ -le 0) { return }
    while (Get-Process -Id $pid_ -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 30
    }
}

function Run-Step([string]$tag, [string[]]$args_) {
    $stamp = Get-Date -Format "HH:mm:ss"
    $log = Join-Path $LogDir "doubleout_${tag}_s${Seed}_$($Device.Replace(':','')).log"
    $err = $log.Replace(".log", ".err")
    Write-Host "[$stamp] [chain s$Seed $Device] -> $tag"
    $p = Start-Process -FilePath "python" -ArgumentList $args_ `
        -RedirectStandardOutput $log -RedirectStandardError $err `
        -NoNewWindow -PassThru
    Wait-Process -Id $p.Id
    if ($p.ExitCode -ne 0) {
        Write-Host "[$tag] FAILED with exit $($p.ExitCode); see $err"
    } else {
        Write-Host "[$tag] DONE"
    }
}

# Wait for the PC-SSTNet teacher run for this seed to finish.
Wait-ForPid -pid_ $PrevPid

$outer = @("0","1","2","3","4","5","6","7","8","9","10","11","12","13","14")

# 1) LPTR-light teacher cross-fit (needed by WMTD student via Pareto fusion)
Run-Step "lptr_teacher" @(
    "experiments/train_doubleout_teachers.py",
    "--teacher","pcsst_lptr_light","--task","3class",
    "--seed","$Seed","--outer") + $outer + @("--device",$Device)

# 2) PC-SSTNet single-student under double-out (mean-teacher headline)
Run-Step "pcsstnet_student" @(
    "experiments/train_pmt_lptr_v2_doubleout.py",
    "--method","pcsstnet","--task","3class",
    "--seed","$Seed","--outer") + $outer + @("--device",$Device)

# 3) LPTR-light single-student under double-out (tail-teacher headline)
Run-Step "lptr_student" @(
    "experiments/train_pmt_lptr_v2_doubleout.py",
    "--method","pcsst_lptr_light","--task","3class",
    "--seed","$Seed","--outer") + $outer + @("--device",$Device)

# 4) MTD baseline student (PMT KD only, no A/B/D correctors)
Run-Step "mtd_baseline_student" @(
    "experiments/train_pmt_lptr_v2_doubleout.py",
    "--method","pcsst_pmt_student","--task","3class",
    "--seed","$Seed","--outer") + $outer + @(
    "--device",$Device,
    "--lambda_pmt_kd","1.0",
    "--lambda_tail_kd","0.0",
    "--lambda_mean_kd","0.0",
    "--lambda_cbce_trans","0.0")

# 5) WMTD student (full A+B+D correctors)
Run-Step "wmtd_student" @(
    "experiments/train_pmt_lptr_v2_doubleout.py",
    "--method","pcsst_pmt_v2","--task","3class",
    "--seed","$Seed","--outer") + $outer + @(
    "--device",$Device)

# 6) Optional fill-in: seed-0 PC-SSTNet/LPTR-light single-student double-out
#    (used to populate Block 1 of Table 2; only the s1/GPU0 chain runs this).
if ($Seed -eq 1) {
    Run-Step "pcsstnet_student_s0" @(
        "experiments/train_pmt_lptr_v2_doubleout.py",
        "--method","pcsstnet","--task","3class",
        "--seed","0","--outer") + $outer + @("--device",$Device)
    Run-Step "lptr_student_s0" @(
        "experiments/train_pmt_lptr_v2_doubleout.py",
        "--method","pcsst_lptr_light","--task","3class",
        "--seed","0","--outer") + $outer + @("--device",$Device)
}

$stamp = Get-Date -Format "HH:mm:ss"
Write-Host "[$stamp] [chain s$Seed $Device] all stages COMPLETE"
