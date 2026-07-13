r"""External feature-level validation of WearMTD-style mean--tail distillation
on SWELL-HRV (Kaggle release).

The Kaggle release exposes pre-computed HRV features (35 columns) and 3-class
work-condition labels (no stress / interruption / time pressure) but strips
subject identifiers (``datasetId`` is constant), so subject-blind LOSO is not
recoverable from this file.  We therefore frame this as *external
feature-level validation*: does the WearMTD distillation principle (mean and
tail teachers fused into one student under three deterministic correctors)
transfer to a different cohort and a different sensor regime, where it has to
operate on tabular HRV features rather than on raw chest signals?

Protocol
--------
* 5-fold stratified CV on the union of ``train.csv`` and ``test.csv``.
* Three seeds per method.
* Per-class loss weighting on training only (no test-fold information).
* Calibration via temperature scaling on a held-out 10% of the train split.

Methods
-------
* Logistic regression  -- linear baseline.
* XGBoost              -- strong tabular baseline.
* MLP (3-layer)        -- deep baseline matching the architecture used by KD.
* MTD-lite (mean only) -- KD from a single mean teacher into the same MLP.
* MTD-lite (full)      -- WearMTD-style distillation from two complementary
                          teachers (mean / tail) into one student under
                          (A) agreement-gated TailKD, (B) class-balanced
                          transported risk, (D) confidence-gated MeanKD.

Reporting
---------
AccW, balanced accuracy, macro-F1, AUROC (one-vs-rest macro), ECE
(15-bin top-label), worst-class F1, mean$\pm$SD over 5 folds $\times$ 3 seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "swell" / "hrv dataset" / "data" / "final"
RESULT_DIR = ROOT / "results" / "swell_external"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {"no stress": 0, "interruption": 1, "time pressure": 2}
LABEL_NAMES = ["no_stress", "interruption", "time_pressure"]


# ---------------------------------------------------------------------------
# Data loading + per-fold standardization
# ---------------------------------------------------------------------------
def load_swell() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    tr = pd.read_csv(DATA_DIR / "train.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")
    df = pd.concat([tr, te], ignore_index=True)
    df = df[df["condition"].isin(LABEL_MAP.keys())].reset_index(drop=True)
    feat_cols = [c for c in df.columns if c not in ("datasetId", "condition")]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["condition"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    # SWELL features have heavy-tailed VLF/LF/HF; clip extreme values to
    # +-6 sigma (computed once per fold inside the CV) for numerical stability.
    return X, y, feat_cols


def make_covariate_shift_split(X: np.ndarray, y: np.ndarray,
                               feat_cols: List[str], pivot: str = "HR",
                               train_frac: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Stratify per class by ``pivot`` and put the lower fraction into train.

    The Kaggle train/test split is window-level shuffled, so the standard
    5-fold CV saturates at ~99% accuracy.  To probe a realistic
    distribution shift relevant to wearable deployment we partition each
    class by a per-subject-like physiological pivot (default: median heart
    rate): rows below the per-class pivot quantile go to train, the rest go
    to test.  This forces the classifier to extrapolate to a heart-rate
    regime largely absent from the training cohort -- a coarse but
    well-defined proxy for the inter-subject covariate shift that motivates
    WearMTD's tail-robust distillation.
    """
    if pivot not in feat_cols:
        raise ValueError(f"pivot column {pivot} not found")
    j = feat_cols.index(pivot)
    train_mask = np.zeros_like(y, dtype=bool)
    for c in np.unique(y):
        cls_idx = np.where(y == c)[0]
        thr = np.quantile(X[cls_idx, j], train_frac)
        train_mask[cls_idx[X[cls_idx, j] <= thr]] = True
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(~train_mask)[0]
    return train_idx, test_idx


# ---------------------------------------------------------------------------
# Metrics: AccW, BalAcc, Macro-F1, AUROC, ECE, worst-class F1
# ---------------------------------------------------------------------------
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


def class_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    accs = np.zeros(n_classes, dtype=np.float32)
    for c in range(n_classes):
        mask = y_true == c
        if mask.any():
            accs[c] = (y_pred[mask] == c).mean()
    return accs


def evaluate(probs: np.ndarray, y: np.ndarray, n_classes: int = 3) -> Dict[str, float]:
    pred = probs.argmax(axis=1)
    f1_per = f1_score(y, pred, labels=list(range(n_classes)),
                      average=None, zero_division=0)
    return {
        "AccW": float(accuracy_score(y, pred)),
        "BalAcc": float(balanced_accuracy_score(y, pred)),
        "MacroF1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "AUROC": float(roc_auc_score(y, probs, multi_class="ovr",
                                     average="macro", labels=list(range(n_classes)))),
        "ECE": expected_calibration_error(probs, y),
        "WorstClassF1": float(f1_per.min()),
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128,
                 depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_mlp(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
            n_classes: int, *, device: str, seed: int,
            class_weighted: bool = False, distil_target: np.ndarray | None = None,
            epochs: int = 30, batch_size: int = 1024, lr: float = 1e-3,
            kd_temp: float = 2.0, kd_weight: float = 1.0,
            extra_loss_fn=None, extra_weight: float = 0.0) -> MLP:
    torch.manual_seed(seed)
    model = MLP(X_tr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    if class_weighted:
        counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
        w = (counts.sum() / np.clip(counts, 1, None)) ** 0.5
        w = torch.tensor(w / w.mean(), device=device, dtype=torch.float32)
    else:
        w = None

    Xt = torch.from_numpy(X_tr).float().to(device)
    yt = torch.from_numpy(y_tr).long().to(device)
    Xv = torch.from_numpy(X_va).float().to(device)
    yv = torch.from_numpy(y_va).long().to(device)
    if distil_target is not None:
        tt = torch.from_numpy(distil_target).float().to(device)
    else:
        tt = None

    n = Xt.shape[0]
    best_va = math.inf
    best_state = None
    patience = 6
    bad = 0
    for ep in range(1, epochs + 1):
        idx = torch.randperm(n, device=device)
        model.train()
        ep_loss = 0.0
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            logits = model(Xt[b])
            loss = F.cross_entropy(logits, yt[b], weight=w)
            if tt is not None:
                lp = F.log_softmax(logits / kd_temp, dim=-1)
                loss = loss + kd_weight * (kd_temp * kd_temp) * F.kl_div(
                    lp, tt[b], reduction="batchmean")
            if extra_loss_fn is not None and extra_weight > 0.0:
                loss = loss + extra_weight * extra_loss_fn(model, logits, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item()) * b.numel()
        ep_loss /= n
        model.eval()
        with torch.no_grad():
            va_loss = float(F.cross_entropy(model(Xv), yv).item())
        if va_loss < best_va - 1e-4:
            best_va = va_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_probs(model: MLP, X: np.ndarray, *, device: str,
                  temperature: float = 1.0) -> np.ndarray:
    Xt = torch.from_numpy(X).float().to(device)
    with torch.no_grad():
        logits = model(Xt) / temperature
        return F.softmax(logits, dim=-1).cpu().numpy()


def fit_temperature(model: MLP, X_va: np.ndarray, y_va: np.ndarray,
                    *, device: str) -> float:
    """Single-parameter temperature scaling on the inner-validation split."""
    Xt = torch.from_numpy(X_va).float().to(device)
    yt = torch.from_numpy(y_va).long().to(device)
    with torch.no_grad():
        logits = model(Xt).detach()
    T = torch.ones(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T.clamp_min(1e-3), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.detach().clamp_min(0.05).item())


# ---------------------------------------------------------------------------
# WearMTD correctors at feature level (A: TailKD, B: CBT, D: MeanKD)
# ---------------------------------------------------------------------------
def make_mtd_correctors(p_pc: np.ndarray, p_lp: np.ndarray, *,
                        kd_temp: float, lambda_tail: float,
                        lambda_cb: float, lambda_mean: float,
                        n_classes: int, class_freq: np.ndarray, device: str):
    """Return an extra-loss closure realising A+B+D correctors over the
    student's logits.  Hyper-parameters mirror the WESAD-side Module values:
    - tail_kd_a = 8, tail_kd_b = 4 (sigmoid sharpness for the agreement gate)
    - mean_kd_entropy_tau = 0.6 (relative to log K)
    """
    pc = torch.from_numpy(p_pc).float().to(device)
    lp = torch.from_numpy(p_lp).float().to(device)
    cb_w = torch.tensor(
        (class_freq.sum() / np.clip(class_freq, 1, None)) ** 0.5,
        device=device, dtype=torch.float32,
    )
    cb_w = cb_w / cb_w.mean()

    H_max = math.log(max(int(n_classes), 2))

    def loss_fn(model: MLP, logits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        log_p_s = F.log_softmax(logits / kd_temp, dim=-1)
        # Module A: agreement-gated TailKD on samples where LP teacher beats PC.
        with torch.no_grad():
            p_pc_b = pc[idx]
            p_lp_b = lp[idx]
            top_pc = p_pc_b.max(dim=-1).values
            top_lp = p_lp_b.max(dim=-1).values
            h_pc = -(p_pc_b * p_pc_b.clamp_min(1e-6).log()).sum(-1)
            h_lp = -(p_lp_b * p_lp_b.clamp_min(1e-6).log()).sum(-1)
            gate_a = (torch.sigmoid(8.0 * (top_lp - top_pc))
                      * torch.sigmoid(4.0 * (h_pc - h_lp)))
            t_lp = (p_lp_b ** (1.0 / kd_temp))
            t_lp = t_lp / t_lp.sum(-1, keepdim=True).clamp_min(1e-6)
        kl_a = F.kl_div(log_p_s, t_lp, reduction="none").sum(-1)
        l_a = (gate_a * kl_a).sum() / gate_a.sum().clamp_min(1.0)
        # Module B: class-balanced KL toward the fused teacher (alpha=0.4).
        with torch.no_grad():
            p_fused = 0.4 * p_pc_b + 0.6 * p_lp_b
            t_b = (p_fused ** (1.0 / kd_temp))
            t_b = t_b / t_b.sum(-1, keepdim=True).clamp_min(1e-6)
            true_lab = p_fused.argmax(-1)
            cb_per = cb_w[true_lab]
        kl_b = F.kl_div(log_p_s, t_b, reduction="none").sum(-1)
        l_b = (cb_per * kl_b).mean()
        # Module D: confidence-gated KL toward the mean (PC) teacher.
        with torch.no_grad():
            ent_pc_norm = h_pc / H_max
            gate_d = (ent_pc_norm < 0.6).float()
            t_d = (p_pc_b ** (1.0 / kd_temp))
            t_d = t_d / t_d.sum(-1, keepdim=True).clamp_min(1e-6)
        kl_d = F.kl_div(log_p_s, t_d, reduction="none").sum(-1)
        l_d = (gate_d * kl_d).sum() / gate_d.sum().clamp_min(1.0)
        return (kd_temp * kd_temp) * (
            lambda_tail * l_a + lambda_cb * l_b + lambda_mean * l_d
        )

    return loss_fn


# ---------------------------------------------------------------------------
# Per-fold runner
# ---------------------------------------------------------------------------
@dataclass
class FoldResult:
    method: str
    seed: int
    fold: int
    metrics: Dict[str, float]


def run_one_fold(X: np.ndarray, y: np.ndarray, fold: int, train_idx: np.ndarray,
                 test_idx: np.ndarray, *, methods: List[str], seed: int,
                 device: str) -> List[FoldResult]:
    rng = np.random.default_rng(seed * 1000 + fold)
    n_classes = 3
    # Inner train / inner-val split (90/10 stratified).
    perm = rng.permutation(train_idx)
    n_va = max(1, int(0.10 * len(perm)))
    va_idx = perm[:n_va]
    tr_idx = perm[n_va:]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr_idx])
    X_va = scaler.transform(X[va_idx])
    X_te = scaler.transform(X[test_idx])
    X_tr = np.clip(X_tr, -6, 6).astype(np.float32)
    X_va = np.clip(X_va, -6, 6).astype(np.float32)
    X_te = np.clip(X_te, -6, 6).astype(np.float32)
    y_tr = y[tr_idx]
    y_va = y[va_idx]
    y_te = y[test_idx]
    class_freq = np.bincount(y_tr, minlength=n_classes).astype(np.float32)

    out: List[FoldResult] = []

    if "logreg" in methods:
        m = LogisticRegression(max_iter=400, multi_class="ovr",
                               class_weight="balanced", n_jobs=-1, C=1.0)
        m.fit(X_tr, y_tr)
        probs = m.predict_proba(X_te)
        out.append(FoldResult("logreg", seed, fold, evaluate(probs, y_te, n_classes)))

    if "xgb" in methods:
        try:
            from xgboost import XGBClassifier
            sample_w = (class_freq.sum() / np.clip(class_freq, 1, None))[y_tr]
            m = XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                tree_method="hist", n_jobs=4,
                objective="multi:softprob", num_class=n_classes,
                eval_metric="mlogloss", verbosity=0, random_state=seed,
            )
            m.fit(X_tr, y_tr, sample_weight=sample_w)
            probs = m.predict_proba(X_te)
            out.append(FoldResult("xgb", seed, fold, evaluate(probs, y_te, n_classes)))
        except Exception as e:
            print(f"  xgb skipped: {e}")

    if "mlp" in methods:
        m = fit_mlp(X_tr, y_tr, X_va, y_va, n_classes,
                    device=device, seed=seed, class_weighted=True,
                    epochs=30, batch_size=1024, lr=1e-3)
        T = fit_temperature(m, X_va, y_va, device=device)
        probs = predict_probs(m, X_te, device=device, temperature=T)
        out.append(FoldResult("mlp", seed, fold, evaluate(probs, y_te, n_classes)))

    if any(name in methods for name in ("mtd_mean", "mtd_full")):
        # Two specialized teachers
        teacher_pc = fit_mlp(X_tr, y_tr, X_va, y_va, n_classes, device=device,
                             seed=seed, class_weighted=False,
                             epochs=30, batch_size=1024, lr=1e-3)
        teacher_lp = fit_mlp(X_tr, y_tr, X_va, y_va, n_classes, device=device,
                             seed=seed + 100, class_weighted=True,
                             epochs=30, batch_size=1024, lr=1e-3)
        T_pc = fit_temperature(teacher_pc, X_va, y_va, device=device)
        T_lp = fit_temperature(teacher_lp, X_va, y_va, device=device)
        probs_pc_tr = predict_probs(teacher_pc, X_tr, device=device, temperature=T_pc)
        probs_lp_tr = predict_probs(teacher_lp, X_tr, device=device, temperature=T_lp)
        # Mean-only distillation: student trained against PC teacher only.
        if "mtd_mean" in methods:
            m_mean = fit_mlp(
                X_tr, y_tr, X_va, y_va, n_classes,
                device=device, seed=seed + 200, class_weighted=False,
                distil_target=probs_pc_tr.astype(np.float32),
                epochs=30, batch_size=1024, lr=1e-3, kd_weight=1.0,
            )
            T_m = fit_temperature(m_mean, X_va, y_va, device=device)
            probs = predict_probs(m_mean, X_te, device=device, temperature=T_m)
            out.append(FoldResult("mtd_mean", seed, fold, evaluate(probs, y_te, n_classes)))
        # Full WearMTD-style: PC + LP teachers + correctors A+B+D.
        if "mtd_full" in methods:
            corr = make_mtd_correctors(
                probs_pc_tr, probs_lp_tr, kd_temp=2.0,
                lambda_tail=0.30, lambda_cb=0.20, lambda_mean=0.20,
                n_classes=n_classes, class_freq=class_freq, device=device,
            )
            # Pareto-fuse with bias toward the tail teacher (alpha = 0.4 mean,
            # 0.6 tail), matching the WESAD-side default; the soft-label
            # blend is kept smooth so the correctors carry the operating-point
            # adjustment.
            fused = (0.4 * probs_pc_tr + 0.6 * probs_lp_tr).astype(np.float32)
            m_full = fit_mlp(
                X_tr, y_tr, X_va, y_va, n_classes,
                device=device, seed=seed + 300, class_weighted=True,
                distil_target=fused, kd_weight=0.5,
                epochs=30, batch_size=1024, lr=1e-3,
                extra_loss_fn=corr, extra_weight=1.0,
            )
            T_f = fit_temperature(m_full, X_va, y_va, device=device)
            probs = predict_probs(m_full, X_te, device=device, temperature=T_f)
            out.append(FoldResult("mtd_full", seed, fold, evaluate(probs, y_te, n_classes)))

    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--methods", nargs="+",
                   default=["logreg", "xgb", "mlp", "mtd_mean", "mtd_full"])
    p.add_argument("--max_rows", type=int, default=80000,
                   help="Subsample for speed; <=0 keeps all rows")
    p.add_argument("--out", default=str(RESULT_DIR / "swell_external.json"))
    p.add_argument("--mode", choices=["cv", "shift"], default="cv",
                   help="cv: stratified k-fold on shuffled rows;"
                        " shift: lower-HR -> train / upper-HR -> test")
    p.add_argument("--shift_pivot", default="HR")
    p.add_argument("--shift_frac", type=float, default=0.5)
    args = p.parse_args()

    print(f"[swell-ext] device={args.device} mode={args.mode}", flush=True)
    X, y, feat_cols = load_swell()
    print(f"[swell-ext] full X={X.shape} y class counts={np.bincount(y)}",
          flush=True)
    if args.max_rows > 0 and X.shape[0] > args.max_rows:
        rng = np.random.default_rng(0)
        # stratified subsample
        per_cls = []
        for c in range(3):
            idx_c = np.where(y == c)[0]
            n_c = min(len(idx_c), args.max_rows // 3 + 1)
            per_cls.append(rng.choice(idx_c, n_c, replace=False))
        sel = np.concatenate(per_cls)
        rng.shuffle(sel)
        X, y = X[sel], y[sel]
        print(f"[swell-ext] subsampled X={X.shape} y={np.bincount(y)}", flush=True)

    if args.mode == "cv":
        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=0)
        splits = list(enumerate(skf.split(X, y)))
    else:
        tr_idx, te_idx = make_covariate_shift_split(
            X, y, feat_cols, pivot=args.shift_pivot, train_frac=args.shift_frac)
        print(f"[swell-ext] covariate shift on {args.shift_pivot}@{args.shift_frac}: "
              f"train={len(tr_idx)} y={np.bincount(y[tr_idx])} | "
              f"test={len(te_idx)} y={np.bincount(y[te_idx])}", flush=True)
        splits = [(0, (tr_idx, te_idx))]

    all_results: List[FoldResult] = []
    t0 = time.time()
    for seed in args.seeds:
        for fi, (tr_idx, te_idx) in splits:
            t1 = time.time()
            res = run_one_fold(X, y, fi, tr_idx, te_idx,
                               methods=args.methods, seed=seed,
                               device=args.device)
            all_results.extend(res)
            dt = time.time() - t1
            print(f"[swell-ext] seed={seed} fold={fi} done in {dt:.1f}s, "
                  f"{len(res)} methods", flush=True)
            for r in res:
                print(f"    {r.method:10s} | "
                      f"AccW={r.metrics['AccW']:.4f}  "
                      f"BalAcc={r.metrics['BalAcc']:.4f}  "
                      f"F1={r.metrics['MacroF1']:.4f}  "
                      f"AUROC={r.metrics['AUROC']:.4f}  "
                      f"ECE={r.metrics['ECE']:.4f}  "
                      f"WCF1={r.metrics['WorstClassF1']:.4f}",
                      flush=True)

    rows = [
        {"method": r.method, "seed": r.seed, "fold": r.fold, **r.metrics}
        for r in all_results
    ]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"[swell-ext] wrote {args.out}", flush=True)

    # Aggregate.
    df = pd.DataFrame(rows)
    summary = df.groupby("method").agg(
        AccW_mean=("AccW", "mean"), AccW_std=("AccW", "std"),
        BalAcc_mean=("BalAcc", "mean"), BalAcc_std=("BalAcc", "std"),
        F1_mean=("MacroF1", "mean"), F1_std=("MacroF1", "std"),
        AUROC_mean=("AUROC", "mean"), AUROC_std=("AUROC", "std"),
        ECE_mean=("ECE", "mean"), ECE_std=("ECE", "std"),
        WCF1_mean=("WorstClassF1", "mean"), WCF1_std=("WorstClassF1", "std"),
    ).round(4)
    print("\n=== Aggregate over folds * seeds ===")
    print(summary.to_string())
    summary.to_csv(RESULT_DIR / "swell_external_summary.csv")
    print(f"[swell-ext] total time {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
