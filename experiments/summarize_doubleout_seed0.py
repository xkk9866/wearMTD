"""Aggregate the 15-fold double-out seed-0 panel for WearMTD vs PMT baseline.

Reads the per-fold ``.npy`` artefacts written by the strict-blind nested LOSO
runner under ``results/doubleout_blind/{model}_3class_s0/fold_{s:02d}.npy``
and computes (a) per-subject metrics and (b) the corpus-level mean/tail
statistics required by the paper (AccW, BalAcc, Macro-F1, ECE, worst-subject
accuracy, SCV20, AURC).

Usage::

    python experiments/summarize_doubleout_seed0.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOOUT_ROOT = ROOT / "results" / "doubleout_blind"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WESAD_SUBJECTS = ["S2","S3","S4","S5","S6","S7","S8","S9","S10","S11","S13","S14","S15","S16","S17"]


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1])
        if not mask.any():
            continue
        acc = (pred[mask] == y[mask]).mean()
        avg = conf[mask].mean()
        ece += (mask.sum() / n) * abs(acc - avg)
    return float(ece)


def load_fold(model: str, seed: int, fold: int) -> Dict[str, np.ndarray] | None:
    p = DOOUT_ROOT / f"{model}_3class_s{seed}" / f"fold_{fold:02d}.npy"
    if not p.exists():
        return None
    obj = np.load(p, allow_pickle=True).item()
    return obj


def per_subject_metrics(obj: Dict[str, np.ndarray]) -> Dict[str, float]:
    probs = obj.get("y_prob", obj.get("probs"))
    y = obj["y_true"]
    pred = obj.get("y_pred")
    if pred is None:
        pred = probs.argmax(axis=1)
    n_classes = probs.shape[1]
    acc = float((pred == y).mean())
    # balanced accuracy (one-vs-rest)
    accs = []
    for c in range(n_classes):
        m = y == c
        if m.any():
            accs.append((pred[m] == c).mean())
    bal_acc = float(np.mean(accs)) if accs else acc
    # macro-F1
    f1s = []
    for c in range(n_classes):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))
    ece = expected_calibration_error(probs, y)
    return {"AccW": acc, "BalAcc": bal_acc, "MacroF1": macro_f1, "ECE": ece}


def aggregate(model: str, seed: int = 0) -> Dict[str, float]:
    rows: List[Dict[str, float]] = []
    found = 0
    for fold in range(15):
        obj = load_fold(model, seed, fold)
        if obj is None:
            continue
        m = per_subject_metrics(obj)
        m["fold"] = fold
        m["subject"] = WESAD_SUBJECTS[fold]
        rows.append(m)
        found += 1
    if found == 0:
        return {"model": model, "n_folds": 0}
    accs = np.array([r["AccW"] for r in rows])
    bals = np.array([r["BalAcc"] for r in rows])
    f1s = np.array([r["MacroF1"] for r in rows])
    eces = np.array([r["ECE"] for r in rows])
    mean_acc = float(np.mean(accs))
    sd_acc = float(np.std(accs, ddof=1))
    median_acc = float(np.median(accs))
    p20_acc = float(np.percentile(accs, 20))  # SCV20: bottom 20% mean acc
    bottom20 = np.sort(accs)[: max(1, int(np.ceil(0.20 * len(accs))))]
    scv20 = float(bottom20.mean())
    worst_acc = float(accs.min())
    return {
        "model": model,
        "seed": seed,
        "n_folds": found,
        "AccW_mean": round(mean_acc, 4),
        "AccW_std": round(sd_acc, 4),
        "AccW_median": round(median_acc, 4),
        "BalAcc_mean": round(float(np.mean(bals)), 4),
        "BalAcc_std": round(float(np.std(bals, ddof=1)), 4),
        "MacroF1_mean": round(float(np.mean(f1s)), 4),
        "MacroF1_std": round(float(np.std(f1s, ddof=1)), 4),
        "ECE_mean": round(float(np.mean(eces)), 4),
        "ECE_std": round(float(np.std(eces, ddof=1)), 4),
        "WorstAcc": round(worst_acc, 4),
        "SCV20": round(scv20, 4),
        "per_subject": rows,
    }


def main() -> int:
    summary: Dict[str, Dict[str, float]] = {}
    for model in ("pcsst_pmt_v2", "pcsst_pmt_student"):
        s = aggregate(model, seed=0)
        summary[model] = s
        print(f"\n=== {model} | seed=0 | n_folds={s.get('n_folds', 0)} ===")
        keys = ("AccW_mean","AccW_std","AccW_median","BalAcc_mean","MacroF1_mean",
                "ECE_mean","WorstAcc","SCV20")
        for k in keys:
            if k in s:
                print(f"  {k}: {s[k]}")
        if "per_subject" in s:
            print("  per-subject AccW:")
            for r in sorted(s["per_subject"], key=lambda x: x["AccW"]):
                print(f"    {r['subject']:>3s} (fold {r['fold']:>2d}): "
                      f"AccW={r['AccW']:.4f}  BalAcc={r['BalAcc']:.4f}  "
                      f"F1={r['MacroF1']:.4f}  ECE={r['ECE']:.4f}")
    out = OUT_DIR / "doubleout_15fold_seed0_summary.json"
    summary_for_json = {k: {kk: vv for kk, vv in s.items() if kk != "per_subject"}
                        for k, s in summary.items()}
    summary_for_json["per_subject"] = {k: s.get("per_subject", []) for k, s in summary.items()}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary_for_json, f, indent=2)
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
