r"""CASE (Continuously Annotated Signals of Emotion) external validation.

Uses interpolated physiological + annotation CSVs under ``data/case_full/CASE_full``.
Physiological streams are at 1000\,Hz; annotations at 20\,Hz (valence / arousal on
$\sim$0.5--9.5).

Protocol
--------
* **Features:** fixed-length windows on raw modalities (ECG, BVP, GSR, RSP, SKT,
  three EMG channels).  Per channel we compute mean, std, min, max over the
  window $\Rightarrow$ $8\times4=32$ features (ECG, BVP, GSR, RSP, SKT, three EMGs).  Default window $=10$\,s, stride
  $=1$\,s, label taken at the window end time via linear interpolation of the
  annotation track.
* **Tasks**
    * ``arousal_bin`` --- $y=\mathbb{I}(\text{arousal}\ge 5)$ (scale midpoint).
    * ``valence_bin`` --- $y=\mathbb{I}(\text{valence}\ge 5)$.
    * ``affect_3`` --- \{low arousal\} / \{high arousal, low valence\} /
      \{high arousal, high valence\} (classes may be imbalanced).
* **Evaluation:** strict **leave-one-subject-out** (30 folds): standardise
  features on training subjects only per fold.
* **Methods:** same tabular stack as ``swell_external`` (LogReg, XGBoost, MLP,
  MTD-lite mean-only, MTD-lite full with A+B+D correctors).

Results are written under ``results/case_external/``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.swell_external import (  # noqa: E402
    MLP,
    FoldResult,
    evaluate,
    expected_calibration_error,
    fit_mlp,
    fit_temperature,
    make_mtd_correctors,
    predict_probs,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

CASE_ROOT = ROOT / "data" / "case_full" / "CASE_full" / "data" / "interpolated"
RESULT_DIR = ROOT / "results" / "case_external"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

PHYS_COLS = ["ecg", "bvp", "gsr", "rsp", "skt", "emg_zygo", "emg_coru", "emg_trap"]


def _load_subject_pair(
    sub_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return daqtime, phys (n, 8), annotation times (s), valence, arousal."""
    phys_path = CASE_ROOT / "physiological" / f"sub_{sub_id}.csv"
    ann_path = CASE_ROOT / "annotations" / f"sub_{sub_id}.csv"
    if not phys_path.exists():
        raise FileNotFoundError(phys_path)
    p = pd.read_csv(phys_path, usecols=["daqtime"] + PHYS_COLS)
    a = pd.read_csv(ann_path, usecols=["jstime", "valence", "arousal"])
    phys = p[PHYS_COLS].to_numpy(dtype=np.float32)
    daq = p["daqtime"].to_numpy(dtype=np.int64)
    t_ann = (a["jstime"].to_numpy(dtype=np.float64) / 1000.0)
    v = a["valence"].to_numpy(dtype=np.float32)
    ar = a["arousal"].to_numpy(dtype=np.float32)
    return daq, phys, t_ann, v, ar


def _window_features(
    phys: np.ndarray,
    t_start_samp: int,
    t_end_samp: int,
) -> np.ndarray:
    x = phys[t_start_samp:t_end_samp]
    if x.shape[0] < (t_end_samp - t_start_samp):
        return np.full(32, np.nan, dtype=np.float32)
    feats = []
    for j in range(x.shape[1]):
        col = x[:, j]
        feats.extend(
            [float(col.mean()), float(col.std()), float(col.min()), float(col.max())]
        )
    return np.asarray(feats, dtype=np.float32)


def build_subject_arrays(
    sub_id: int,
    *,
    window_sec: float = 10.0,
    stride_sec: float = 1.0,
    task: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """All windows for one subject: X (n_win, 32), y (n_win,)."""
    _, phys, t_ann, v_ann, a_ann = _load_subject_pair(sub_id)
    n = phys.shape[0]
    max_t = n / 1000.0
    win_samples = int(window_sec * 1000)
    stride_samples = int(stride_sec * 1000)
    if stride_samples < 1:
        stride_samples = 1

    # Interpolate valence/arousal at arbitrary t in annotation range.
    order = np.argsort(t_ann)
    t_s = t_ann[order]
    v_s = v_ann[order]
    a_s = a_ann[order]

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    t_end = window_sec
    while t_end <= max_t - 1e-6:
        end_samp = int(round(t_end * 1000))
        start_samp = end_samp - win_samples
        if start_samp < 0:
            t_end += stride_sec
            continue
        feat = _window_features(phys, start_samp, end_samp)
        if np.isnan(feat).any():
            t_end += stride_sec
            continue
        va = float(np.interp(t_end, t_s, v_s))
        aa = float(np.interp(t_end, t_s, a_s))

        if task == "arousal_bin":
            y = int(aa >= 5.0)
        elif task == "valence_bin":
            y = int(va >= 5.0)
        elif task == "affect_3":
            if aa < 5.0:
                y = 0
            elif va < 5.0:
                y = 1
            else:
                y = 2
        else:
            raise ValueError(task)

        X_list.append(feat)
        y_list.append(y)
        t_end += stride_sec

    if not X_list:
        return np.zeros((0, 32), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(X_list, axis=0), np.asarray(y_list, dtype=np.int64)


def load_full_case(
    task: str,
    *,
    window_sec: float,
    stride_sec: float,
    max_subjects: int = 30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Stack all subjects with ``subject_id`` index per row."""
    X_all: List[np.ndarray] = []
    y_all: List[np.ndarray] = []
    sub_ids: List[int] = []
    for sid in range(1, max_subjects + 1):
        try:
            Xs, ys = build_subject_arrays(
                sid, window_sec=window_sec, stride_sec=stride_sec, task=task
            )
        except FileNotFoundError:
            continue
        if len(ys) == 0:
            continue
        X_all.append(Xs)
        y_all.append(ys)
        sub_ids.extend([sid] * len(ys))
    if not X_all:
        raise RuntimeError("No CASE subjects loaded — check CASE_ROOT path.")
    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    subj = np.asarray(sub_ids, dtype=np.int64)
    return X, y, subj, sorted(set(sub_ids))


def metrics_with_tail(probs: np.ndarray, y: np.ndarray, subj: np.ndarray,
                     n_classes: int) -> Dict[str, float]:
    pred = probs.argmax(axis=1)
    if n_classes == 2:
        if len(np.unique(y)) < 2:
            auroc = 0.5
        else:
            auroc = float(roc_auc_score(y, probs[:, 1]))
        f1_per = f1_score(y, pred, labels=[0, 1], average=None, zero_division=0)
        base = {
            "AccW": float(accuracy_score(y, pred)),
            "BalAcc": float(balanced_accuracy_score(y, pred)),
            "MacroF1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "AUROC": auroc,
            "ECE": expected_calibration_error(probs, y),
            "WorstClassF1": float(f1_per.min()),
        }
    else:
        base = evaluate(probs, y, n_classes)
    accs = []
    for s in np.unique(subj):
        m = subj == s
        if m.any():
            accs.append(float((pred[m] == y[m]).mean()))
    accs_arr = np.asarray(accs, dtype=np.float64)
    worst = float(accs_arr.min()) if len(accs_arr) else 0.0
    bottom20 = np.sort(accs_arr)[: max(1, int(np.ceil(0.20 * len(accs_arr))))]
    scv20 = float(bottom20.mean()) if len(bottom20) else 0.0
    base["WAcc"] = worst
    base["SCV20"] = scv20
    return base


def run_one_fold_loso(
    X: np.ndarray, y: np.ndarray, subj: np.ndarray,
    test_sid: int,
    *,
    methods: List[str], seed: int, device: str, n_classes: int,
) -> List[FoldResult]:
    rng = np.random.default_rng(seed * 10000 + test_sid)
    tr = subj != test_sid
    te = subj == test_sid
    tr_idx = np.where(tr)[0]
    te_idx = np.where(te)[0]
    if len(te_idx) == 0:
        return []

    perm = rng.permutation(tr_idx)
    n_va = max(1, int(0.10 * len(perm)))
    va_idx = perm[:n_va]
    tr_inner = perm[n_va:]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr_inner])
    X_va = scaler.transform(X[va_idx])
    X_te = scaler.transform(X[te_idx])
    X_tr = np.clip(X_tr, -6, 6).astype(np.float32)
    X_va = np.clip(X_va, -6, 6).astype(np.float32)
    X_te = np.clip(X_te, -6, 6).astype(np.float32)
    y_tr = y[tr_inner]
    y_va = y[va_idx]
    y_te = y[te_idx]
    sub_te = subj[te_idx]

    class_freq = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    out: List[FoldResult] = []

    if "logreg" in methods:
        m = LogisticRegression(max_iter=500, multi_class="ovr",
                               class_weight="balanced", n_jobs=1, C=1.0)
        m.fit(X_tr, y_tr)
        probs = m.predict_proba(X_te)
        met = metrics_with_tail(probs, y_te, sub_te, n_classes)
        out.append(FoldResult("logreg", seed, test_sid, met))

    if "xgb" in methods and XGBClassifier is not None:
        sample_w = (class_freq.sum() / np.clip(class_freq, 1, None))[y_tr]
        if n_classes == 2:
            m = XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.1,
                tree_method="hist", n_jobs=4,
                objective="binary:logistic", eval_metric="logloss",
                verbosity=0, random_state=seed,
            )
        else:
            m = XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.1,
                tree_method="hist", n_jobs=4,
                objective="multi:softprob", num_class=n_classes,
                eval_metric="mlogloss", verbosity=0, random_state=seed,
            )
        m.fit(X_tr, y_tr, sample_weight=sample_w)
        probs = m.predict_proba(X_te)
        met = metrics_with_tail(probs, y_te, sub_te, n_classes)
        out.append(FoldResult("xgb", seed, test_sid, met))
    elif "xgb" in methods:
        print("[case] xgb skipped (xgboost not installed)", flush=True)

    if "mlp" in methods:
        m = fit_mlp(
            X_tr, y_tr, X_va, y_va, n_classes,
            device=device, seed=seed, class_weighted=True,
            epochs=40, batch_size=512, lr=1e-3,
        )
        T = fit_temperature(m, X_va, y_va, device=device)
        probs = predict_probs(m, X_te, device=device, temperature=T)
        met = metrics_with_tail(probs, y_te, sub_te, n_classes)
        out.append(FoldResult("mlp", seed, test_sid, met))

    if any(name in methods for name in ("mtd_mean", "mtd_full")):
        teacher_pc = fit_mlp(
            X_tr, y_tr, X_va, y_va, n_classes, device=device,
            seed=seed, class_weighted=False,
            epochs=40, batch_size=512, lr=1e-3,
        )
        teacher_lp = fit_mlp(
            X_tr, y_tr, X_va, y_va, n_classes, device=device,
            seed=seed + 101, class_weighted=True,
            epochs=40, batch_size=512, lr=1e-3,
        )
        T_pc = fit_temperature(teacher_pc, X_va, y_va, device=device)
        T_lp = fit_temperature(teacher_lp, X_va, y_va, device=device)
        probs_pc_tr = predict_probs(teacher_pc, X_tr, device=device, temperature=T_pc)
        probs_lp_tr = predict_probs(teacher_lp, X_tr, device=device, temperature=T_lp)

        if "mtd_mean" in methods:
            m_mean = fit_mlp(
                X_tr, y_tr, X_va, y_va, n_classes,
                device=device, seed=seed + 200, class_weighted=False,
                distil_target=probs_pc_tr.astype(np.float32),
                epochs=40, batch_size=512, lr=1e-3, kd_weight=1.0,
            )
            T_m = fit_temperature(m_mean, X_va, y_va, device=device)
            probs = predict_probs(m_mean, X_te, device=device, temperature=T_m)
            met = metrics_with_tail(probs, y_te, sub_te, n_classes)
            out.append(FoldResult("mtd_mean", seed, test_sid, met))

        if "mtd_full" in methods:
            corr = make_mtd_correctors(
                probs_pc_tr, probs_lp_tr, kd_temp=2.0,
                lambda_tail=0.30, lambda_cb=0.20, lambda_mean=0.20,
                n_classes=n_classes, class_freq=class_freq, device=device,
            )
            fused = (0.4 * probs_pc_tr + 0.6 * probs_lp_tr).astype(np.float32)
            m_full = fit_mlp(
                X_tr, y_tr, X_va, y_va, n_classes,
                device=device, seed=seed + 300, class_weighted=True,
                distil_target=fused, kd_weight=0.5,
                epochs=40, batch_size=512, lr=1e-3,
                extra_loss_fn=corr, extra_weight=1.0,
            )
            T_f = fit_temperature(m_full, X_va, y_va, device=device)
            probs = predict_probs(m_full, X_te, device=device, temperature=T_f)
            met = metrics_with_tail(probs, y_te, sub_te, n_classes)
            out.append(FoldResult("mtd_full", seed, test_sid, met))

    return out


def n_classes_for_task(task: str) -> int:
    if task in ("arousal_bin", "valence_bin"):
        return 2
    if task == "affect_3":
        return 3
    raise ValueError(task)


def main() -> int:
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--task", choices=["arousal_bin", "valence_bin", "affect_3"],
                   nargs="+", default=["arousal_bin", "valence_bin", "affect_3"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--methods", nargs="+",
                   default=["logreg", "xgb", "mlp", "mtd_mean", "mtd_full"])
    p.add_argument("--window_sec", type=float, default=10.0)
    p.add_argument("--stride_sec", type=float, default=1.0)
    p.add_argument("--max_subjects", type=int, default=30,
                   help="Use subject IDs 1..K only (debug / partial runs)")
    p.add_argument("--out_dir", default=str(RESULT_DIR))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for task in args.task:
        nc = n_classes_for_task(task)
        print(f"\n[case] === task={task} (n_classes={nc}) ===", flush=True)
        t0 = time.time()
        X, y, subj, subjects = load_full_case(
            task, window_sec=args.window_sec, stride_sec=args.stride_sec,
            max_subjects=args.max_subjects,
        )
        print(f"[case] X={X.shape} y counts={np.bincount(y, minlength=nc)} "
              f"subjects={len(subjects)}", flush=True)

        all_rows: List[Dict] = []
        for seed in args.seeds:
            for sid in subjects:
                t1 = time.time()
                res = run_one_fold_loso(
                    X, y, subj, sid,
                    methods=args.methods, seed=seed, device=args.device,
                    n_classes=nc,
                )
                for r in res:
                    row = {"task": task, "method": r.method, "seed": r.seed,
                           "test_subject": r.fold, **r.metrics}
                    all_rows.append(row)
                    print(
                        f"  seed={seed} held_out=sub_{sid} | {r.method:10s} "
                        f"AccW={r.metrics['AccW']:.4f} F1={r.metrics['MacroF1']:.4f} "
                        f"ECE={r.metrics['ECE']:.4f} WAcc={r.metrics['WAcc']:.4f}",
                        flush=True,
                    )
                print(f"  [time] {time.time()-t1:.1f}s", flush=True)

        json_path = out_dir / f"case_{task}_loso_raw.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, indent=2)
        print(f"[case] wrote {json_path}", flush=True)

        df = pd.DataFrame(all_rows)
        summ = df.groupby(["task", "method"]).agg(
            AccW_mean=("AccW", "mean"), AccW_std=("AccW", "std"),
            MacroF1_mean=("MacroF1", "mean"), ECE_mean=("ECE", "mean"),
            WAcc_mean=("WAcc", "mean"), SCV20_mean=("SCV20", "mean"),
        ).round(4)
        csv_path = out_dir / f"case_{task}_loso_summary.csv"
        summ.to_csv(csv_path)
        print(summ.to_string())
        print(f"[case] summary -> {csv_path} total {time.time()-t0:.1f}s", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
