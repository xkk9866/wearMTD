"""
Evaluation metrics with proper LOSO aggregation.

This module is the single source of truth for the metrics reported in
PC-SSTNet papers / appendices.  It provides

  * window-level classification metrics (acc, macro-F1, kappa, AUROC, ECE,
    balanced accuracy)
  * LOSO aggregation across folds (per-fold list, mean, bootstrap 95% CI,
    pooled)
  * fairness / worst-user statistics (worst-subject acc / F1 / balanced acc,
    10th-percentile subject acc, std across subjects)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)


@dataclass
class FoldResult:
    subject_id: int
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray                # (n, n_classes)
    gauge_viol: Optional[float] = None       # mean L2 logit change (Gaussian prior)
    gauge_viol_emp: Optional[float] = None   # mean L2 logit change (empirical prior)


# ---------------------------------------------------------------------------
# Expected calibration error
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true, y_prob, n_bins: int = 15) -> float:
    """Compute ECE (Guo et al. 2017)."""
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    correct = (pred == y_true).astype(np.float32)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = conf[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


# ---------------------------------------------------------------------------
# Per-fold and aggregate metrics
# ---------------------------------------------------------------------------
def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           y_prob: np.ndarray | None = None,
                           num_classes: int = 3) -> Dict[str, float]:
    m = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    if y_prob is not None:
        try:
            if num_classes == 2:
                m["auroc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                m["auroc"] = float(
                    roc_auc_score(
                        y_true, y_prob,
                        multi_class="ovr", average="macro",
                    )
                )
            m["ece"] = expected_calibration_error(y_true, y_prob)
        except ValueError:
            # happens when a class is missing from a fold
            pass
    return m


def bootstrap_ci(values: Sequence[float],
                 n_boot: int = 10_000,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Non-parametric bootstrap CI of the mean."""
    rng = np.random.default_rng(0)
    v = np.asarray(values)
    means = [rng.choice(v, size=len(v), replace=True).mean()
             for _ in range(n_boot)]
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def aggregate_loso(folds: List[FoldResult], num_classes: int = 3):
    per_fold = []
    for f in folds:
        per_fold.append(
            classification_metrics(f.y_true, f.y_pred, f.y_prob, num_classes)
        )
    keys = list(per_fold[0].keys())
    summary = {}
    for k in keys:
        vals = [p[k] for p in per_fold if k in p]
        mean, lo, hi = bootstrap_ci(vals)
        summary[k] = {"mean": mean, "lo": lo, "hi": hi,
                      "per_fold": vals}
    # pooled metrics
    ytrue = np.concatenate([f.y_true for f in folds])
    ypred = np.concatenate([f.y_pred for f in folds])
    yprob = np.concatenate([f.y_prob for f in folds])
    summary["pooled"] = classification_metrics(
        ytrue, ypred, yprob, num_classes
    )
    gvs = [f.gauge_viol for f in folds if f.gauge_viol is not None]
    if gvs:
        summary["gauge_viol"] = {
            "mean": float(np.mean(gvs)),
            "per_fold": gvs,
        }
    gvs_e = [f.gauge_viol_emp for f in folds if f.gauge_viol_emp is not None]
    if gvs_e:
        summary["gauge_viol_emp"] = {
            "mean": float(np.mean(gvs_e)),
            "per_fold": gvs_e,
        }
    # Fairness / per-subject worst-case stats.  These are the headline
    # "deployment" numbers: a method that has high mean accuracy but a 30%
    # worst-subject accuracy is unfit for new-user deployment.
    per_acc = summary["acc"]["per_fold"]
    per_f1 = summary["f1_macro"]["per_fold"]
    per_bal = summary.get("balanced_acc", {}).get("per_fold", per_acc)
    summary["worst_subject_acc"] = float(np.min(per_acc))
    summary["worst_subject_f1"] = float(np.min(per_f1))
    summary["worst_subject_balanced_acc"] = float(np.min(per_bal))
    summary["q10_subject_acc"] = float(np.quantile(per_acc, 0.1))
    summary["std_subject_acc"] = float(np.std(per_acc))
    summary["std_subject_f1"] = float(np.std(per_f1))
    # Subject-CVaR (bottom-q) deployment metrics: average accuracy of
    # the q-fraction worst subjects.  More stable than the single
    # worst-subject and aligned with the training-time tail-aware
    # objective; reported alongside ``worst_subject_acc`` so reviewers
    # can verify the tail is not driven by a single outlier subject.
    def _bottom_q(arr: List[float], q: float) -> float:
        a = np.asarray(arr, dtype=float)
        if a.size == 0:
            return 0.0
        k = max(1, int(np.ceil(q * a.size)))
        return float(np.sort(a)[:k].mean())

    summary["scvar_acc_q20"] = _bottom_q(per_acc, 0.20)
    summary["scvar_acc_q30"] = _bottom_q(per_acc, 0.30)
    summary["scvar_f1_q20"]  = _bottom_q(per_f1, 0.20)
    summary["scvar_f1_q30"]  = _bottom_q(per_f1, 0.30)
    summary["per_subject_id"] = [int(f.subject_id) for f in folds]
    return summary


# ---------------------------------------------------------------------------
# Per-subject report helper
# ---------------------------------------------------------------------------
def per_subject_table(folds: List[FoldResult],
                      num_classes: int = 3) -> List[Dict[str, float]]:
    """Compact per-subject row, used for the appendix per-subject table."""
    rows: List[Dict[str, float]] = []
    for f in folds:
        m = classification_metrics(f.y_true, f.y_pred, f.y_prob, num_classes)
        rows.append({"subject_id": int(f.subject_id), "n": int(len(f.y_true)),
                     **m})
    return rows
