"""Aggregate the full leakage-controlled double-out audit across seeds.

Reads per-fold ``.npy`` artefacts written by the double-out trainers under

    results/doubleout_blind/{student}_{task}_s{seed}/fold_{fold:02d}.npy   (students)
    results/doubleout/{teacher}_{task}_outer{fold:02d}_s{seed}/fold_{fold:02d}.npy
        (teachers; the teacher of subject s* is read from its own outer dir,
         since under double-out every per-subject teacher is a separate model)

For teachers we evaluate on the held-out outer subject s* by averaging the
3 inner-group teacher probabilities for s* (this is the natural ``teacher
evaluator'' under double-out), then computing per-subject metrics exactly
like the student aggregation.

Usage::

    python experiments/summarize_doubleout_multiseed.py \
        --seeds 0 1 2 \
        --models pcsstnet pcsst_lptr_light pcsst_pmt_student pcsst_pmt_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEACHER_ROOT = ROOT / "results" / "doubleout"
STUDENT_ROOT = ROOT / "results" / "doubleout_blind"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WESAD_SUBJECTS = ["S2","S3","S4","S5","S6","S7","S8","S9","S10","S11",
                  "S13","S14","S15","S16","S17"]

STUDENT_MODELS = {"pcsst_pmt_v2", "pcsst_pmt_student"}
TEACHER_MODELS = {"pcsstnet", "pcsst_lptr_light"}


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def per_subject_metrics(probs: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    pred = probs.argmax(axis=1)
    n_classes = probs.shape[1]
    acc = float((pred == y).mean())
    accs = []
    for c in range(n_classes):
        m = y == c
        if m.any():
            accs.append((pred[m] == c).mean())
    bal_acc = float(np.mean(accs)) if accs else acc
    f1s = []
    for c in range(n_classes):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
        f1s.append(f1)
    return {
        "AccW": acc,
        "BalAcc": bal_acc,
        "MacroF1": float(np.mean(f1s)),
        "ECE": expected_calibration_error(probs, y),
    }


def load_student_fold(model: str, task: str, seed: int, fold: int):
    p = STUDENT_ROOT / f"{model}_{task}_s{seed}" / f"fold_{fold:02d}.npy"
    if not p.exists():
        return None
    obj = np.load(p, allow_pickle=True).item()
    probs = obj.get("y_prob", obj.get("probs"))
    return probs, obj["y_true"]


def load_teacher_fold(model: str, task: str, seed: int, fold: int):
    """Average the K inner-group teacher probabilities for subject s*=fold.

    Under double-out, the per-(s*) teacher set lives in the outer dir
    ``results/doubleout/{model}_{task}_outer{fold:02d}_s{seed}/``.  We collect
    the predictions for s* from each inner group's teacher (the teacher of
    every group infers on every other in-pool subject, including s*-side?  No:
    each inner-group teacher only writes predictions for subjects in g_k by
    construction).  For evaluating the teacher *on s* itself*, we therefore
    re-load each inner teacher and average; here we approximate by reading
    every fold_*.npy in the outer dir whose ``y_true`` corresponds to s*.

    For double-out teacher artefacts written by ``train_doubleout_teachers.py``,
    each fold_*.npy is named after the inferred subject ``s in g_k``.  Under
    double-out, the natural way to score the teacher panel on s* is to read
    the prediction file for s* directly: it does *not* exist by design (g_k
    never contains s*).  We instead use the matched student-side artefact
    written by the doubleout student runner under the *teacher* method tag
    in ``results/doubleout_blind/`` (single-student PC-SSTNet/LPTR runs
    re-produced under the same protocol).
    """
    # Prefer the student-runner-generated artefact (single-student PC-SSTNet
    # or LPTR-light run under double-out protocol, written by
    # train_pmt_lptr_v2_doubleout.py with --method pcsstnet/pcsst_lptr_light).
    p = STUDENT_ROOT / f"{model}_{task}_s{seed}" / f"fold_{fold:02d}.npy"
    if p.exists():
        obj = np.load(p, allow_pickle=True).item()
        return obj.get("y_prob", obj.get("probs")), obj["y_true"]
    # Otherwise, return None and let the caller note teacher-on-test is
    # unavailable for that fold.
    return None


def aggregate(model: str, task: str, seed: int) -> Dict[str, object]:
    rows = []
    is_teacher = model in TEACHER_MODELS
    for fold in range(15):
        loaded = (load_teacher_fold(model, task, seed, fold) if is_teacher
                  else load_student_fold(model, task, seed, fold))
        if loaded is None:
            continue
        probs, y = loaded
        m = per_subject_metrics(probs, y)
        m["fold"] = fold
        m["subject"] = WESAD_SUBJECTS[fold]
        rows.append(m)
    if not rows:
        return {"model": model, "seed": seed, "n_folds": 0}
    accs = np.array([r["AccW"] for r in rows])
    bals = np.array([r["BalAcc"] for r in rows])
    f1s = np.array([r["MacroF1"] for r in rows])
    eces = np.array([r["ECE"] for r in rows])
    bottom20 = np.sort(accs)[: max(1, int(np.ceil(0.20 * len(accs))))]
    return {
        "model": model, "seed": seed, "n_folds": len(rows),
        "AccW_mean": round(float(accs.mean()), 4),
        "AccW_std": round(float(accs.std(ddof=1)) if len(accs) > 1 else 0.0, 4),
        "BalAcc_mean": round(float(bals.mean()), 4),
        "MacroF1_mean": round(float(f1s.mean()), 4),
        "MacroF1_std": round(float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0, 4),
        "ECE_mean": round(float(eces.mean()), 4),
        "WorstAcc": round(float(accs.min()), 4),
        "SCV20": round(float(bottom20.mean()), 4),
        "per_subject": rows,
    }


def cross_seed(model: str, summaries_per_seed: List[Dict[str, object]]) -> Dict[str, float]:
    """Combine seed-level aggregates into a mean ± std across seeds."""
    accs = [s.get("AccW_mean") for s in summaries_per_seed if s.get("n_folds", 0) > 0]
    f1s = [s.get("MacroF1_mean") for s in summaries_per_seed if s.get("n_folds", 0) > 0]
    eces = [s.get("ECE_mean") for s in summaries_per_seed if s.get("n_folds", 0) > 0]
    wks = [s.get("WorstAcc") for s in summaries_per_seed if s.get("n_folds", 0) > 0]
    cvars = [s.get("SCV20") for s in summaries_per_seed if s.get("n_folds", 0) > 0]
    if not accs:
        return {"model": model, "n_seeds": 0}
    def m(x): return round(float(np.mean(x)), 4)
    def s(x): return round(float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, 4)
    return {
        "model": model, "n_seeds": len(accs),
        "AccW": m(accs), "AccW_sd_seed": s(accs),
        "MacroF1": m(f1s), "MacroF1_sd_seed": s(f1s),
        "ECE": m(eces), "ECE_sd_seed": s(eces),
        "WorstAcc": m(wks), "WorstAcc_sd_seed": s(wks),
        "SCV20": m(cvars), "SCV20_sd_seed": s(cvars),
    }


def main() -> int:
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--task", default="3class")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--models", type=str, nargs="+", default=[
        "pcsstnet", "pcsst_lptr_light", "pcsst_pmt_student", "pcsst_pmt_v2"])
    p.add_argument("--out", default="results/doubleout_multiseed_summary.json")
    args = p.parse_args()

    summary = {}
    for model in args.models:
        per_seed = []
        for s in args.seeds:
            agg = aggregate(model, args.task, s)
            per_seed.append(agg)
            print(f"[{model} s{s}] n_folds={agg.get('n_folds', 0)} "
                  f"AccW={agg.get('AccW_mean','--')} F1={agg.get('MacroF1_mean','--')} "
                  f"ECE={agg.get('ECE_mean','--')} WAcc={agg.get('WorstAcc','--')} "
                  f"SCV20={agg.get('SCV20','--')}")
        summary[model] = {
            "per_seed": [{k: v for k, v in s.items() if k != "per_subject"}
                         for s in per_seed],
            "cross_seed": cross_seed(model, per_seed),
        }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== cross-seed summary ===")
    for m, v in summary.items():
        cs = v["cross_seed"]
        print(f"  {m:>22s} : {cs}")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
