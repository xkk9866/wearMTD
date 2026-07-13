"""Seed-level mean / SD / SEM audit for the WESAD single-out 15-fold panel.

Reads every per-fold .npy under
``results/<root>/<method>_3class_s{seed}/fold_*.npy`` for ``seed in {0,1,2}``,
aggregates each seed by concatenating per-fold predictions, then reports the
3-seed mean, sample SD (ddof=1) and SEM (SD/sqrt(n)).  We use SEM in the
manuscript because n=3 and the literature for small-n seed studies routinely
reports the standard error of the seed mean.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score)


def ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y_pred = np.argmax(y_prob, axis=1)
    confs = y_prob[np.arange(len(y_true)), y_pred]
    correct = (y_pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        idx = (confs > lo) & (confs <= hi)
        if not idx.any():
            continue
        out += idx.mean() * abs(correct[idx].mean() - confs[idx].mean())
    return float(out)


def per_subject_acc(y_true, y_pred, subj):
    out = {}
    for s in np.unique(subj):
        m = subj == s
        out[int(s)] = float((y_pred[m] == y_true[m]).mean())
    return out


def aggregate_seed(folds):
    yt = np.concatenate([np.atleast_1d(f["y_true"]) for f in folds])
    yp = np.concatenate([np.atleast_1d(f["y_pred"]) for f in folds])
    pr = np.concatenate([np.atleast_2d(f["y_prob"]) for f in folds])

    def _subj(f):
        s = f.get("subject_id", f.get("subject"))
        if np.ndim(s) == 0:
            n = len(np.atleast_1d(f["y_true"]))
            return np.full(n, int(s))
        return np.atleast_1d(s)

    sj = np.concatenate([_subj(f) for f in folds])
    n_classes = pr.shape[1]
    accw = float(accuracy_score(yt, yp))
    f1m = float(f1_score(yt, yp, average="macro"))
    if n_classes == 2:
        auc = float(roc_auc_score(yt, pr[:, 1]))
    else:
        auc = float(roc_auc_score(yt, pr, multi_class="ovr"))
    e = ece(yt, pr)
    pa = per_subject_acc(yt, yp, sj)
    accs = np.array(sorted(pa.values()))
    n20 = max(1, int(np.ceil(0.20 * len(accs))))
    n30 = max(1, int(np.ceil(0.30 * len(accs))))
    wacc = float(accs[0])
    scv20 = float(accs[:n20].mean())
    scv30 = float(accs[:n30].mean())
    sd_sigma = float(np.std(list(pa.values()), ddof=1))
    yp_sub_f1 = []
    for s in np.unique(sj):
        m = sj == s
        yp_sub_f1.append(float(f1_score(yt[m], yp[m], average="macro")))
    wf1 = float(min(yp_sub_f1))
    return {"AccW": accw, "F1": f1m, "AUROC": auc, "ECE": e,
            "WAcc": wacc, "WF1": wf1, "SCV20": scv20, "SCV30": scv30,
            "SD_sigma": sd_sigma}


def load_method(root, method, seeds):
    seed_metrics = []
    for s in seeds:
        d = os.path.join(root, f"{method}_3class_s{s}")
        if not os.path.isdir(d):
            continue
        folds = []
        for f in sorted(os.listdir(d)):
            if not f.endswith(".npy"):
                continue
            obj = np.load(os.path.join(d, f), allow_pickle=True).item()
            folds.append(obj)
        if not folds:
            continue
        seed_metrics.append(aggregate_seed(folds))
    if not seed_metrics:
        return {}, {}, {}, 0
    keys = list(seed_metrics[0].keys())
    n = len(seed_metrics)
    mean = {k: float(np.mean([m[k] for m in seed_metrics])) for k in keys}
    sd = {k: float(np.std([m[k] for m in seed_metrics], ddof=1))
          if n > 1 else 0.0 for k in keys}
    sem = {k: sd[k] / math.sqrt(n) if n > 1 else 0.0 for k in keys}
    return mean, sd, sem, n


def fmt_line(mean, sd, sem, scale=100.0):
    parts = []
    for k in ["AccW", "F1", "AUROC", "ECE", "WAcc", "WF1", "SCV20",
              "SD_sigma"]:
        m = mean.get(k, float("nan")) * scale
        s = sd.get(k, 0.0) * scale
        e = sem.get(k, 0.0) * scale
        parts.append(f"{k}={m:5.2f}  SD={s:.2f}  SE={e:.2f}")
    return "\n  ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results/seed_variance_audit.json")
    args = ap.parse_args()

    methods = [
        ("results/blind_pmt", "pcsst_pmt_student", "MTD baseline"),
        ("results/blind_pmt", "pcsst_pmt_cbce", "+ B only"),
        ("results/pmt_v2_full/pmt6_BD", "pcsst_pmt_v2", "+ B + D"),
        ("results/pmt_v2_full/pmt5_ABD", "pcsst_pmt_v2", "WearMTD (A+B+D)"),
        ("results/blind_pmt", "pcsst_pmt_tailkd", "+ A only (in progress)"),
        ("results/blind_pmt", "pcsst_pmt_meankd", "+ D only (in progress)"),
    ]

    out = {}
    for root, m, label in methods:
        mean, sd, sem, n = load_method(root, m, args.seeds)
        print(f"\n=== {label}  (n_seeds={n})")
        print("  " + fmt_line(mean, sd, sem))
        out[label] = {"mean": mean, "sd": sd, "sem": sem, "n_seeds": n,
                      "root": root, "method": m}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
