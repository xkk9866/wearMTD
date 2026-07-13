"""Small lambda-sensitivity sweep for PMT-LPTR-v2 on the 9-fold pilot
panel.  Single seed.  This is the evidence we report under the
"Pre-registered Hyperparameter Screening" subsection of the paper.

We vary one corrector weight at a time around the headline setting
``(lambda_A, lambda_B, lambda_D) = (0.10, 0.03, 0.20)``:

    lambda_A in {0.05, 0.20}
    lambda_B in {0.05}
    lambda_D in {0.10, 0.30}

Output is written to ``results/sensitivity/<config>/``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


CONFIGS = [
    # name,                   lambda_A, lambda_B, lambda_D
    ("a005_b003_d020",        0.05,     0.03,     0.20),
    ("a020_b003_d020",        0.20,     0.03,     0.20),
    ("a010_b005_d020",        0.10,     0.05,     0.20),
    ("a010_b003_d010",        0.10,     0.03,     0.10),
    ("a010_b003_d030",        0.10,     0.03,     0.30),
]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_folds", type=int, default=9)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--early_stop_patience", type=int, default=12)
    p.add_argument("--cache", default="data/processed/wesad_cache.npz")
    p.add_argument("--cuda_visible", default=None)
    p.add_argument("--configs", nargs="+", default=None,
                   help="Only run these config names.")
    args = p.parse_args()

    selected = CONFIGS if args.configs is None else \
        [c for c in CONFIGS if c[0] in set(args.configs)]
    if not selected:
        print("No matching configs.", file=sys.stderr)
        return 1

    rc = 0
    for name, la, lb, ld in selected:
        out_dir = ROOT / "results" / "sensitivity" / name
        cmd = [sys.executable,
               str(ROOT / "experiments" / "strict_blind_loso.py"),
               "--task", "3class",
               "--seeds", str(args.seed),
               "--models", "pcsst_pmt_v2",
               "--epochs", str(args.epochs),
               "--early_stop_patience", str(args.early_stop_patience),
               "--max_folds", str(args.max_folds),
               "--cache", args.cache,
               "--device", "cuda",
               "--result_dir", str(out_dir),
               "--no_resume",
               "--lambda_tail_kd", str(la),
               "--lambda_cbce_trans", str(lb),
               "--lambda_mean_kd", str(ld),
               "--mean_kd_entropy_tau", "0.6"]
        env = os.environ.copy()
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        env.setdefault("PYTHONUNBUFFERED", "1")
        if args.cuda_visible is not None:
            env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible
        print(f"\n=== sensitivity config={name}  λA={la} λB={lb} λD={ld}",
              flush=True)
        print(" ".join(cmd), flush=True)
        rc = subprocess.call(cmd, env=env) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
