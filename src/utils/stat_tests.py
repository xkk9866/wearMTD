"""
Statistical tests for paired per-subject comparisons in subject-independent
wearable affect recognition.

WESAD has only 15 subjects, so a single mean accuracy is *never* enough to
support a method claim.  This module provides the paired tests every CCF-A /
CCF-B reviewer expects:

    * paired Wilcoxon signed-rank between two methods on the same set of
      held-out subjects (the standard non-parametric test for matched
      samples)
    * paired bootstrap confidence interval on the mean of the per-subject
      score difference
    * helpers to compute worst-subject / q10-subject metrics from a list of
      ``FoldResult``

The convention is: a positive ``diff`` means method A is better than method B.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from src.utils.metrics import FoldResult, classification_metrics


# ---------------------------------------------------------------------------
# Paired tests
# ---------------------------------------------------------------------------
@dataclass
class PairedTestResult:
    n: int
    mean_a: float
    mean_b: float
    mean_diff: float
    median_diff: float
    wilcoxon_stat: float
    wilcoxon_p: float
    bootstrap_ci_lo: float
    bootstrap_ci_hi: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "n": self.n,
            "mean_a": self.mean_a, "mean_b": self.mean_b,
            "mean_diff": self.mean_diff, "median_diff": self.median_diff,
            "wilcoxon_stat": self.wilcoxon_stat, "wilcoxon_p": self.wilcoxon_p,
            "bootstrap_ci_lo": self.bootstrap_ci_lo,
            "bootstrap_ci_hi": self.bootstrap_ci_hi,
        }


def paired_wilcoxon(per_subj_a: Sequence[float],
                    per_subj_b: Sequence[float]) -> Tuple[float, float]:
    """Paired Wilcoxon signed-rank test.

    Returns (statistic, two-sided p-value).  When all paired differences are
    zero (degenerate) we report (0.0, 1.0) instead of letting scipy raise.
    """
    a = np.asarray(per_subj_a, dtype=np.float64)
    b = np.asarray(per_subj_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = a - b
    if np.all(diff == 0):
        return 0.0, 1.0
    try:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return 0.0, 1.0


def paired_bootstrap_ci(per_subj_a: Sequence[float],
                        per_subj_b: Sequence[float],
                        n_boot: int = 10_000,
                        alpha: float = 0.05,
                        seed: int = 0) -> Tuple[float, float, float]:
    """Paired bootstrap CI of mean(a-b).  Resamples *subjects* (rows), not
    samples within a subject, to respect the LOSO unit of analysis.

    Returns (mean_diff, ci_lo, ci_hi).
    """
    a = np.asarray(per_subj_a, dtype=np.float64)
    b = np.asarray(per_subj_b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(diff)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = diff[idx].mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(diff.mean()), float(lo), float(hi)


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Holm--Bonferroni adjusted *p*-values (step-up formula).

    For hypotheses with ordered *p*-values $p_{(1)}\\le\\cdots\\le p_{(m)}$,
    the adjusted value for the $i$-th smallest is
    $\\max_{j\\le i} \\min\\{1,\\,(m-j+1)p_{(j)}\\}$ in 1-based indexing,
    equivalently $\\max_{j\\le i} (m-j)p_{(j)}$ when using 0-based $j$.

    Apply separately to each family of tests (e.g.\ eight baseline
    comparisons for window accuracy and eight for macro-F1).
    """
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    sp = p[order]
    adj_sorted = np.zeros(n, dtype=np.float64)
    for i in range(n):
        cand = [(n - j) * sp[j] for j in range(i + 1)]
        adj_sorted[i] = float(min(1.0, max(cand)))
    out = np.empty(n, dtype=np.float64)
    out[order] = adj_sorted
    return out


def compare_methods(per_subj_a: Sequence[float],
                    per_subj_b: Sequence[float],
                    n_boot: int = 10_000,
                    alpha: float = 0.05,
                    seed: int = 0) -> PairedTestResult:
    """One-shot paired comparison: mean / median diff, Wilcoxon, bootstrap CI."""
    a = np.asarray(per_subj_a, dtype=np.float64)
    b = np.asarray(per_subj_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    stat, p = paired_wilcoxon(a, b)
    md, lo, hi = paired_bootstrap_ci(a, b, n_boot=n_boot, alpha=alpha, seed=seed)
    return PairedTestResult(
        n=len(a), mean_a=float(a.mean()), mean_b=float(b.mean()),
        mean_diff=md, median_diff=float(np.median(a - b)),
        wilcoxon_stat=stat, wilcoxon_p=p,
        bootstrap_ci_lo=lo, bootstrap_ci_hi=hi,
    )


# ---------------------------------------------------------------------------
# Per-subject metric extraction from FoldResults
# ---------------------------------------------------------------------------
def per_subject_metric(folds: Sequence[FoldResult],
                       metric: str = "acc",
                       num_classes: int = 3) -> Dict[int, float]:
    """Compute a single per-subject metric (acc, f1_macro, balanced_acc, ...)
    keyed by subject id."""
    out: Dict[int, float] = {}
    for f in folds:
        m = classification_metrics(f.y_true, f.y_pred, f.y_prob, num_classes)
        if metric not in m:
            raise KeyError(f"metric '{metric}' not in {list(m.keys())}")
        out[int(f.subject_id)] = float(m[metric])
    return out


def aligned_per_subject(folds_a: Sequence[FoldResult],
                        folds_b: Sequence[FoldResult],
                        metric: str = "acc",
                        num_classes: int = 3,
                        ) -> Tuple[List[int], List[float], List[float]]:
    """Return aligned lists ``(subject_ids, vals_a, vals_b)`` over the common
    subject set, sorted by subject id.  Mismatched subject lists raise.
    """
    ma = per_subject_metric(folds_a, metric, num_classes)
    mb = per_subject_metric(folds_b, metric, num_classes)
    common = sorted(set(ma.keys()) & set(mb.keys()))
    if len(common) != len(ma) or len(common) != len(mb):
        raise ValueError(
            f"subject sets differ: A={sorted(ma)}  B={sorted(mb)}"
        )
    return common, [ma[s] for s in common], [mb[s] for s in common]


# ---------------------------------------------------------------------------
# Worst-subject / q-tile statistics
# ---------------------------------------------------------------------------
def worst_subject_metric(folds: Sequence[FoldResult],
                         metric: str = "acc",
                         num_classes: int = 3) -> float:
    vals = list(per_subject_metric(folds, metric, num_classes).values())
    return float(np.min(vals))


def q_subject_metric(folds: Sequence[FoldResult],
                     q: float = 0.10,
                     metric: str = "acc",
                     num_classes: int = 3) -> float:
    vals = list(per_subject_metric(folds, metric, num_classes).values())
    return float(np.quantile(vals, q))
