"""
Quick smoke-validation runner for the new RATS-PhysioNet vs the
PC-SSTNet baseline.

Goal: short-run sanity check (~5 outer LOSO folds, single seed, reduced
epochs) that can be launched on GPU 0 and GPU 1 in parallel so we can
decide whether to commit to a full multi-seed sweep.

Usage::

    # Launches both methods at once, one on each GPU.
    python experiments/quick_validate.py

    # Override per-method GPU + epochs / fold count:
    python experiments/quick_validate.py --epochs 25 --max_folds 5

The script writes a side-by-side comparison table to
``results/quick_validate/comparison.json`` and prints it to stdout.

Result directories are kept separate from the production sweep so
artefacts can't leak into the headline table:

    results/quick_validate/<method>_<task>_s<seed>/...
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Per-method launcher  (runs the strict-blind experiment as a subprocess so
# we can pin CUDA_VISIBLE_DEVICES per process)
# ---------------------------------------------------------------------------
def _build_cmd(method: str, args, gpu: int) -> List[str]:
    cmd = [
        sys.executable,
        str(ROOT / "experiments" / "strict_blind_loso.py"),
        "--task", args.task,
        "--seeds", str(args.seed),
        "--models", method,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--early_stop_patience", str(args.early_stop_patience),
        "--max_folds", str(args.max_folds),
        "--cache", args.cache,
        "--device", "cuda",
        "--result_dir", args.result_dir,
    ]
    if args.no_resume:
        cmd.append("--no_resume")
    return cmd


def _spawn(method: str, args, gpu: int,
           log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"
    cmd = _build_cmd(method, args, gpu)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[quick] launching {method} on GPU {gpu}\n         "
          f"cmd: {' '.join(cmd)}\n         log: {log_path}", flush=True)
    fh = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
        cwd=str(ROOT),
    )
    proc._log_fh = fh   # keep the file open until process exits
    return proc


def _wait_with_progress(jobs: Dict[str, subprocess.Popen]) -> Dict[str, int]:
    """Wait for all jobs, periodically printing tail of each log."""
    rc: Dict[str, int] = {}
    last_status = time.time()
    while True:
        all_done = True
        for name, proc in list(jobs.items()):
            if name in rc:
                continue
            r = proc.poll()
            if r is None:
                all_done = False
                continue
            rc[name] = int(r)
            try:
                proc._log_fh.flush(); proc._log_fh.close()
            except Exception:
                pass
            print(f"[quick] {name} -> exit {r}", flush=True)
        if all_done:
            break
        # Heartbeat every 60 s
        if time.time() - last_status >= 60:
            print(f"[quick] running... ({sorted(set(jobs)-set(rc))})",
                  flush=True)
            last_status = time.time()
        time.sleep(2.0)
    return rc


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def _load_summary(method: str, args) -> Optional[Dict]:
    path = (Path(args.result_dir) / f"{method}_{args.task}_s{args.seed}"
            / "summary.json")
    if not path.exists():
        return None
    with open(path, "r") as fh:
        return json.load(fh)


_HEADLINE_KEYS = [
    ("acc",                "AccW",        100),
    ("balanced_acc",       "Bal",         100),
    ("f1_macro",           "F1",          100),
    ("auroc",              "AUROC",       100),
    ("ece",                "ECE",         100),
]
_TAIL_KEYS = [
    ("worst_subject_acc",  "WAcc",        100),
    ("scvar_acc_q20",      "SCVaR-Acc20", 100),
    ("std_subject_acc",    "SDσ",         100),
]


def _format_row(s: Dict, scale: int = 100) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, label, sc in _HEADLINE_KEYS + _TAIL_KEYS:
        v = s.get(k)
        if isinstance(v, dict):
            v = v.get("mean")
        if v is None:
            out[label] = float("nan")
        else:
            out[label] = float(v) * sc
    return out


def _print_compare(rows: Dict[str, Dict[str, float]]) -> None:
    methods = list(rows.keys())
    headers = [label for _, label, _ in _HEADLINE_KEYS + _TAIL_KEYS]
    print()
    print(f"{'method':<14}" + "".join(f"{h:>11}" for h in headers))
    print("-" * (14 + 11 * len(headers)))
    for m in methods:
        line = f"{m:<14}" + "".join(
            f"{rows[m][h]:>11.2f}" for h in headers)
        print(line)
    print()
    if "rats" in rows and "pcsstnet" in rows:
        diff = {k: rows["rats"][k] - rows["pcsstnet"][k] for k in headers}
        line = f"{'Δ(rats-pcsst)':<14}" + "".join(
            f"{diff[h]:>+11.2f}" for h in headers)
        print(line)
        print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="3class")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_folds", type=int, default=5,
                   help="Run 5 outer folds for the smoke test.")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--early_stop_patience", type=int, default=6)
    p.add_argument("--cache", type=str,
                   default="data/processed/wesad_cache.npz")
    p.add_argument("--result_dir", type=str,
                   default="results/quick_validate")
    p.add_argument("--no_resume", action="store_true", default=True,
                   help="Smoke test always runs fresh.")
    p.add_argument("--methods", nargs="+",
                   default=["rats", "pcsstnet"],
                   help="Methods to run (max 2 in parallel).")
    p.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    p.add_argument("--sequential", action="store_true",
                   help="Run methods sequentially on a single GPU "
                        "(useful when the second GPU is busy).")
    args = p.parse_args()

    Path(args.result_dir).mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.result_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[quick] task={args.task} seed={args.seed} max_folds={args.max_folds} "
          f"epochs={args.epochs} methods={args.methods}", flush=True)

    t0 = time.time()
    rcs: Dict[str, int] = {}
    if args.sequential or len(args.gpus) < len(args.methods):
        # sequential
        for i, m in enumerate(args.methods):
            gpu = args.gpus[0]
            log_p = log_dir / f"{m}_gpu{gpu}.log"
            proc = _spawn(m, args, gpu, log_p)
            rcs.update(_wait_with_progress({m: proc}))
    else:
        jobs: Dict[str, subprocess.Popen] = {}
        for m, gpu in zip(args.methods, args.gpus):
            log_p = log_dir / f"{m}_gpu{gpu}.log"
            jobs[m] = _spawn(m, args, gpu, log_p)
        rcs = _wait_with_progress(jobs)
    print(f"[quick] all jobs done in {time.time()-t0:.1f} s.", flush=True)

    summaries: Dict[str, Dict] = {}
    rows: Dict[str, Dict[str, float]] = {}
    for m in args.methods:
        s = _load_summary(m, args)
        if s is None:
            print(f"[quick] WARN: no summary for {m}", flush=True)
            continue
        summaries[m] = s
        rows[m] = _format_row(s)

    _print_compare(rows)

    out_path = Path(args.result_dir) / "comparison.json"
    with open(out_path, "w") as fh:
        json.dump({
            "task": args.task,
            "seed": args.seed,
            "max_folds": args.max_folds,
            "epochs": args.epochs,
            "elapsed_sec": time.time() - t0,
            "exit_codes": rcs,
            "rows_pct": rows,
            "raw_summaries": {m: {
                "acc_mean": s.get("acc", {}).get("mean"),
                "f1_mean": s.get("f1_macro", {}).get("mean"),
                "balanced_acc_mean": s.get("balanced_acc", {}).get("mean"),
                "worst_acc": s.get("worst_subject_acc"),
                "scvar_acc_q20": s.get("scvar_acc_q20"),
                "scvar_acc_q30": s.get("scvar_acc_q30"),
                "std_subject_acc": s.get("std_subject_acc"),
                "auroc_mean": s.get("auroc", {}).get("mean"),
                "ece_mean": s.get("ece", {}).get("mean"),
                "per_subject": s.get("per_subject_id"),
            } for m, s in summaries.items()},
        }, fh, indent=2)
    print(f"[quick] wrote -> {out_path}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
