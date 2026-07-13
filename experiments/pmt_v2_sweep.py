"""Run a single PMT-LPTR-v2 candidate sweep configuration.

This is a thin wrapper around ``experiments/strict_blind_loso.py`` so we
can launch a candidate by symbolic name and store its results in a
candidate-specific directory.  Each candidate corresponds to a row in
the ablation and screening matrix.

Usage::

    python experiments/pmt_v2_sweep.py --candidate v2 --seed 0 \
        --max_folds 9 --result_dir results/pmt_v2_screen

Candidates
----------
    pmt0_baseline    PMT-LPTR baseline (fixed alpha, no v2 modules)
    pmt1_tailkd      PMT + Module A (agreement-gated TailKD)
    pmt2_cbce        PMT + Module B (class-balanced transported CE)
    pmt3_tailkd_cbce PMT + Modules A + B
    pmt4_adaptive    PMT + Module C (adaptive Pareto alpha)
    pmt5_ABD         PMT-LPTR-v2 final  (Modules A + B + D)
    pmt6_BD          PMT + Modules B + D
    pmt8_AD          PMT + Modules A + D
    pmt_v2_adaptive  PMT-LPTR-v2 final + Module C
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


CANDIDATES = {
    # name              -> (model_method, extra args)
    "pmt0_baseline":   ("pcsst_pmt_student",      []),
    "pmt1_tailkd":     ("pcsst_pmt_tailkd",       ["--lambda_tail_kd", "0.10"]),
    "pmt2_cbce":       ("pcsst_pmt_cbce",         ["--lambda_cbce_trans", "0.03"]),
    "pmt3_AB":         ("pcsst_pmt_v2",           ["--lambda_tail_kd", "0.10",
                                                    "--lambda_cbce_trans", "0.03",
                                                    "--lambda_mean_kd", "0.0"]),
    "pmt4_adaptive":   ("pcsst_pmt_adaptive",     ["--pmt_adaptive_beta_h", "0.2",
                                                    "--pmt_adaptive_beta_kl", "0.2"]),
    "pmt5_ABD":        ("pcsst_pmt_v2",           ["--lambda_tail_kd", "0.10",
                                                    "--lambda_cbce_trans", "0.03",
                                                    "--lambda_mean_kd", "0.20",
                                                    "--mean_kd_entropy_tau", "0.6"]),
    "pmt6_BD":         ("pcsst_pmt_v2",           ["--lambda_tail_kd", "0.0",
                                                    "--lambda_cbce_trans", "0.03",
                                                    "--lambda_mean_kd", "0.20",
                                                    "--mean_kd_entropy_tau", "0.6"]),
    "pmt8_AD":         ("pcsst_pmt_v2",           ["--lambda_tail_kd", "0.10",
                                                    "--lambda_cbce_trans", "0.0",
                                                    "--lambda_mean_kd", "0.20",
                                                    "--mean_kd_entropy_tau", "0.6"]),
    "pmt7_ABD_adapt":  ("pcsst_pmt_v2_adaptive",  ["--lambda_tail_kd", "0.10",
                                                    "--lambda_cbce_trans", "0.03",
                                                    "--lambda_mean_kd", "0.20",
                                                    "--mean_kd_entropy_tau", "0.6",
                                                    "--pmt_adaptive_beta_h", "0.2",
                                                    "--pmt_adaptive_beta_kl", "0.2"]),
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", required=True, choices=list(CANDIDATES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_folds", type=int, default=9)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--early_stop_patience", type=int, default=12)
    p.add_argument("--cache", default="data/processed/wesad_cache.npz")
    p.add_argument("--result_dir", default="results/pmt_v2_screen")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no_resume", action="store_true",
                   help="Force a fresh run instead of reusing completed fold files.")
    p.add_argument("--cuda_visible", default=None,
                   help="Override CUDA_VISIBLE_DEVICES for this run.")
    args, extra = p.parse_known_args()

    method, candidate_args = CANDIDATES[args.candidate]
    # Each candidate gets its own subdirectory so two candidates that
    # share an underlying ``method`` name never clobber each other.
    candidate_dir = str(Path(args.result_dir) / args.candidate)
    cmd = [
        sys.executable,
        str(ROOT / "experiments" / "strict_blind_loso.py"),
        "--task", "3class",
        "--seeds", str(args.seed),
        "--models", method,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--early_stop_patience", str(args.early_stop_patience),
        "--max_folds", str(args.max_folds),
        "--cache", args.cache,
        "--device", args.device,
        "--result_dir", candidate_dir,
    ] + candidate_args + extra
    if args.no_resume:
        cmd.append("--no_resume")

    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTHONUNBUFFERED", "1")
    if args.cuda_visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible

    print(f"=== candidate={args.candidate}  method={method}", flush=True)
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
