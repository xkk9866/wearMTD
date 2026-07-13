"""
Handcrafted-feature baselines (Schmidt et al. 2018 style).

For each window we compute a standard battery of HRV/EDA/Resp features
(means, std, frequency-band powers, peak statistics) and feed them to a
classical classifier (LDA or Random Forest).  These are not trained end-to-
end; they are fit per-fold via sklearn.

The point of including them: they are the ONLY family that achieves the
original WESAD paper's LOSO numbers (~80% 3-class) without relying on leaky
subject mixing.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _statistical_features(x: np.ndarray) -> np.ndarray:
    # x : (T,)
    x = x.astype(np.float64)
    feats = [
        x.mean(), x.std(), x.min(), x.max(),
        np.median(x), np.percentile(x, 25), np.percentile(x, 75),
        (np.diff(x) ** 2).mean() ** 0.5,          # RMSSD on raw signal
        np.mean(np.abs(np.diff(x))),
    ]
    return np.asarray(feats, dtype=np.float32)


def _spectral_power(x: np.ndarray, fs: int, bands: List[Tuple[float, float]]):
    """Integrated PSD in each band via Welch."""
    from scipy.signal import welch
    nperseg = min(len(x), 1024)
    f, pxx = welch(x, fs=fs, nperseg=nperseg)
    out = []
    for lo, hi in bands:
        mask = (f >= lo) & (f < hi)
        out.append(pxx[mask].sum())
    return np.asarray(out, dtype=np.float32)


def extract_window_features(
    x: np.ndarray, fs: int, modalities: List[str]
) -> np.ndarray:
    """x : (T, d).  Returns (F,) feature vector."""
    feats = []
    for i, m in enumerate(modalities):
        ch = x[:, i]
        feats.append(_statistical_features(ch))
        if m == "ECG":
            feats.append(
                _spectral_power(ch, fs,
                                [(0.04, 0.15), (0.15, 0.4), (0.4, 1.0)])
            )
        elif m == "EDA":
            feats.append(_spectral_power(ch, fs, [(0.0, 0.1), (0.1, 0.5)]))
        elif m == "Resp":
            feats.append(_spectral_power(ch, fs, [(0.1, 0.4), (0.4, 1.0)]))
        elif m == "EMG":
            feats.append(_spectral_power(ch, fs, [(10, 50), (50, 150)]))
        elif m == "Temp":
            feats.append(_spectral_power(ch, fs, [(0.0, 0.1), (0.1, 1.0)]))
    return np.concatenate(feats)


# ---------------------------------------------------------------------------
# Sklearn wrappers
# ---------------------------------------------------------------------------
class _HandcraftedBase:
    """Shared API for handcrafted baselines: fit_windows / predict_windows.

    Expects raw (B, T, d) windows and returns (B,) predictions.
    """

    clf_cls = None
    clf_kwargs: dict = {}

    def __init__(self, fs: int, modalities: List[str]):
        self.fs = fs
        self.modalities = list(modalities)
        self.clf = self.clf_cls(**self.clf_kwargs)

    def _featurize(self, X: np.ndarray) -> np.ndarray:
        feats = np.stack(
            [extract_window_features(x, self.fs, self.modalities) for x in X]
        )
        return feats

    def fit(self, X: np.ndarray, y: np.ndarray):
        F = self._featurize(X)
        # simple per-feature standardisation
        self._mu = F.mean(0)
        self._sd = F.std(0) + 1e-6
        self.clf.fit((F - self._mu) / self._sd, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        F = self._featurize(X)
        return self.clf.predict((F - self._mu) / self._sd)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = self._featurize(X)
        return self.clf.predict_proba((F - self._mu) / self._sd)


class HandcraftedLDA(_HandcraftedBase):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    clf_cls = LinearDiscriminantAnalysis
    clf_kwargs = {}


class HandcraftedRF(_HandcraftedBase):
    from sklearn.ensemble import RandomForestClassifier
    clf_cls = RandomForestClassifier
    clf_kwargs = {"n_estimators": 400, "n_jobs": -1, "random_state": 0}


# ---------------------------------------------------------------------------
# Handcrafted LOSO driver (Schmidt-style, no neural net)
# ---------------------------------------------------------------------------
def run_handcrafted_loso(
    cache_path: str,
    task: str = "3class",
    result_dir: str = "results/handcrafted",
    classifier: str = "lda",
) -> dict:
    """Schmidt-style handcrafted-feature LOSO on WESAD, using cached windows."""
    import json
    import time
    from pathlib import Path
    import numpy as np

    from src.datasets.wesad import WESADDataset
    from src.utils.metrics import FoldResult, aggregate_loso

    meta = np.load(cache_path, allow_pickle=False)
    fs = int(meta["fs"])
    modalities = list(meta["modalities"])
    n_subj = int(meta["baselines"].shape[0])
    num_classes = 3 if task == "3class" else 2

    result_dir_p = Path(result_dir)
    result_dir_p.mkdir(parents=True, exist_ok=True)

    folds = []
    start = time.time()
    for si in range(n_subj):
        train_subj = [j for j in range(n_subj) if j != si]
        train_ds = WESADDataset(cache_path, train_subj, task=task)
        test_ds = WESADDataset(cache_path, [si], task=task)
        if len(test_ds) == 0:
            continue
        Xtr = train_ds.X.astype(np.float32)
        ytr = train_ds.y.astype(np.int64)
        Xte = test_ds.X.astype(np.float32)
        yte = test_ds.y.astype(np.int64)

        if classifier == "lda":
            clf = HandcraftedLDA(fs=fs, modalities=modalities)
        else:
            clf = HandcraftedRF(fs=fs, modalities=modalities)

        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        try:
            prob = clf.predict_proba(Xte)
            # guarantee shape (B, C)
            if prob.shape[1] < num_classes:
                full = np.zeros((len(pred), num_classes), dtype=np.float32)
                classes = getattr(clf.clf, "classes_", np.arange(num_classes))
                for i, c in enumerate(classes):
                    full[:, int(c)] = prob[:, i]
                prob = full
        except Exception:
            prob = np.eye(num_classes, dtype=np.float32)[pred]

        res = FoldResult(
            subject_id=int(test_ds.subjects[0]),
            y_true=yte, y_pred=pred.astype(np.int64),
            y_prob=prob.astype(np.float32),
        )
        folds.append(res)
        np.save(result_dir_p / f"fold_{si:02d}.npy", dict(
            y_true=res.y_true, y_pred=res.y_pred, y_prob=res.y_prob,
            subject_id=res.subject_id,
        ), allow_pickle=True)
        print(f"[handcrafted/{classifier}] fold {si+1}/{n_subj} "
              f"acc={(pred == yte).mean():.3f}", flush=True)

    agg = aggregate_loso(folds, num_classes=num_classes)
    agg["name"] = f"handcrafted_{classifier}"
    agg["elapsed_sec"] = time.time() - start
    with open(result_dir_p / "summary.json", "w") as fh:
        def _jd(o):
            if isinstance(o, np.ndarray): return o.tolist()
            if isinstance(o, (np.float32, np.float64)): return float(o)
            if isinstance(o, (np.int32, np.int64)): return int(o)
            raise TypeError(type(o))
        json.dump(agg, fh, indent=2, default=_jd)
    print(f"[handcrafted/{classifier}] DONE. acc={agg['acc']['mean']:.4f}")
    return agg
