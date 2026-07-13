"""
Evaluation utilities for CSST-Net under the *relaxed* LOSO protocol used by
the WESAD paper family (Schmidt et al. 2018, Malviya & Mal 2022, Oliver &
Dakshit 2025, etc.):

    1. Window-level per-fold metrics (direct softmax argmax on each window)
    2. Session-level per-fold metrics (majority vote within each contiguous
       same-label session of the held-out subject) -- this is the headline
       metric reported in most prior WESAD papers because it smooths
       within-session noise and corresponds to the actual task of classifying
       a multi-minute episode.
    3. Multi-seed softmax ensemble: average the softmax outputs of several
       training seeds before argmax.

All three are computed from the per-fold .npy files written by
``src.method.train.run_loso_csst``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.utils.metrics import (
    FoldResult,
    aggregate_loso,
    classification_metrics,
)


# ---------------------------------------------------------------------------
# Session-level aggregation
# ---------------------------------------------------------------------------
def sessionize(y_true: np.ndarray, y_prob: np.ndarray,
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse a (window-ordered) stream of predictions into one prediction
    per contiguous same-label session.

    Because LOSO datasets concatenate windows in (subject, time) order with
    the label being piecewise-constant, contiguous runs of identical labels
    correspond to a single experimental session (e.g. the 10-min stress
    episode).  We average the softmax over all windows within each run.
    """
    if len(y_true) == 0:
        return y_true.copy(), y_prob.copy()
    boundaries = np.where(np.diff(y_true) != 0)[0] + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(y_true)]
    y_sess = []
    p_sess = []
    for s, e in zip(starts, ends):
        y_sess.append(int(y_true[s]))
        p_sess.append(y_prob[s:e].mean(axis=0))
    return np.asarray(y_sess, dtype=y_true.dtype), np.stack(p_sess)


def session_metrics_from_folds(folds: Sequence[FoldResult],
                               num_classes: int = 3) -> Dict[str, float]:
    """Compute pooled session-level metrics across all folds."""
    y_sess_all, p_sess_all = [], []
    for f in folds:
        ys, ps = sessionize(f.y_true, f.y_prob)
        y_sess_all.append(ys)
        p_sess_all.append(ps)
    y_true = np.concatenate(y_sess_all)
    y_prob = np.concatenate(p_sess_all)
    y_pred = y_prob.argmax(axis=1)
    return classification_metrics(y_true, y_pred, y_prob, num_classes)


def per_fold_session_accuracy(folds: Sequence[FoldResult]) -> np.ndarray:
    """Session-level accuracy for each subject (fold)."""
    accs = []
    for f in folds:
        ys, ps = sessionize(f.y_true, f.y_prob)
        preds = ps.argmax(axis=1)
        accs.append(float((preds == ys).mean()))
    return np.asarray(accs)


# ---------------------------------------------------------------------------
# Per-seed folds -> ensemble folds
# ---------------------------------------------------------------------------
def load_seed_folds(seed_result_dirs: Sequence[Path]) -> List[List[FoldResult]]:
    """Load per-fold .npy files from N seed directories.

    Each seed_result_dir should contain fold_00.npy ... fold_14.npy.
    Returns a list (len=N) of lists (len=15) of FoldResult.
    """
    all_folds: List[List[FoldResult]] = []
    for sd in seed_result_dirs:
        folds: List[FoldResult] = []
        fold_files = sorted(Path(sd).glob("fold_*.npy"))
        for f in fold_files:
            d = np.load(f, allow_pickle=True).item()
            folds.append(FoldResult(
                subject_id=int(d["subject_id"]),
                y_true=np.asarray(d["y_true"]),
                y_pred=np.asarray(d["y_pred"]),
                y_prob=np.asarray(d["y_prob"]),
                gauge_viol=d.get("gauge_viol"),
                gauge_viol_emp=d.get("gauge_viol_emp"),
            ))
        all_folds.append(folds)
    return all_folds


def ensemble_folds(seed_folds: List[List[FoldResult]]) -> List[FoldResult]:
    """Softmax-average folds across seeds (requires matching y_true lengths)."""
    if not seed_folds:
        return []
    ref = seed_folds[0]
    merged: List[FoldResult] = []
    for k in range(len(ref)):
        y_true = ref[k].y_true
        prob = np.mean([sf[k].y_prob for sf in seed_folds], axis=0)
        pred = prob.argmax(axis=1)
        merged.append(FoldResult(
            subject_id=ref[k].subject_id,
            y_true=y_true, y_pred=pred, y_prob=prob,
            gauge_viol=None, gauge_viol_emp=None,
        ))
    return merged


def evaluate_runs(
    seed_result_dirs: Sequence[Path],
    num_classes: int = 3,
    save_to: Path | None = None,
) -> Dict[str, Dict]:
    """End-to-end evaluation: window-level, session-level, per-seed +
    ensemble, writes a JSON summary.
    """
    seed_folds = load_seed_folds(seed_result_dirs)
    n_seeds = len(seed_folds)
    if n_seeds == 0:
        return {}

    report: Dict[str, Dict] = {}

    # Per-seed metrics
    for i, folds in enumerate(seed_folds):
        if not folds:
            continue
        win = aggregate_loso(folds, num_classes=num_classes)
        sess = session_metrics_from_folds(folds, num_classes=num_classes)
        sess_per_fold = per_fold_session_accuracy(folds).tolist()
        report[f"seed_{i}"] = {
            "window": {k: v for k, v in win.items()
                        if k in ("acc", "f1_macro", "kappa", "auroc", "ece",
                                  "worst_subject_acc", "gauge_viol_emp")},
            "session": sess,
            "session_per_fold_acc": sess_per_fold,
        }

    # Ensemble
    if n_seeds >= 2:
        ens_folds = ensemble_folds(seed_folds)
        win_e = aggregate_loso(ens_folds, num_classes=num_classes)
        sess_e = session_metrics_from_folds(ens_folds, num_classes=num_classes)
        sess_per_fold_e = per_fold_session_accuracy(ens_folds).tolist()
        report["ensemble"] = {
            "n_seeds": n_seeds,
            "window": {k: v for k, v in win_e.items()
                        if k in ("acc", "f1_macro", "kappa", "auroc", "ece",
                                  "worst_subject_acc")},
            "session": sess_e,
            "session_per_fold_acc": sess_per_fold_e,
        }

    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        def _jd(o):
            if isinstance(o, np.ndarray): return o.tolist()
            if isinstance(o, (np.float32, np.float64)): return float(o)
            if isinstance(o, (np.int32, np.int64)): return int(o)
            raise TypeError(type(o))
        with open(save_to, "w") as fh:
            json.dump(report, fh, indent=2, default=_jd)

    return report
