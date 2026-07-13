"""
WESAD dataset loader (chest RespiBAN, 700 Hz).

Protocol
--------
We follow the original WESAD paper's setup:
    labels 1 (baseline / neutral), 2 (stress), 3 (amusement)    -> 3-class
    optionally reduced to 2-class: stress (2) vs non-stress (1, 3, 4)

Signals
-------
From the chest sensor we use ECG, EDA, Resp, Temp, EMG and the 3 ACC axes.
For the main experiments we stick with a single fixed subset configurable
through the `modalities` argument; channel dim is kept small because the
signature dimension grows like d^K.

Windowing
---------
We resample from 700 Hz to `target_fs` (default 64 Hz, the same rate that
most WESAD papers use), then cut contiguous (window_sec, stride_sec) windows
where all samples carry the same label.  For each subject a
`baseline_window_sec` slice from the neutral phase is reserved for gauge
estimation and never used for classification.

Output
------
A preprocessing pass once produces  data/processed/wesad_cache.npz  which
is then consumed by a fast torch Dataset.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from math import gcd

from scipy.signal import butter, sosfiltfilt, resample_poly
from torch.utils.data import Dataset

SUBJECTS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9",
            "S10", "S11", "S13", "S14", "S15", "S16", "S17"]

CHEST_FS = 700
LABEL_BASELINE, LABEL_STRESS, LABEL_AMUSE = 1, 2, 3
LABELS_3C = (LABEL_BASELINE, LABEL_STRESS, LABEL_AMUSE)

DEFAULT_MODALITIES = ("ECG", "EDA", "Resp")  # most informative trio


# ---------------------------------------------------------------------------
# Signal pre-processing utilities (first-principles, no heavy deps)
# ---------------------------------------------------------------------------
def _butter_bandpass(fs_in: int, low: Optional[float], high: Optional[float],
                     order: int = 4):
    """Return SOS coefficients (numerically stable for low-freq cutoffs)."""
    nyq = fs_in / 2
    if low is not None and high is not None:
        sos = butter(order, [low / nyq, high / nyq], btype="band",
                     output="sos")
    elif high is not None:
        sos = butter(order, high / nyq, btype="low", output="sos")
    elif low is not None:
        sos = butter(order, low / nyq, btype="high", output="sos")
    else:
        return None
    return sos


_BANDPASS = {
    "ECG":  (0.5, 40.0),
    "EDA":  (None, 5.0),
    "EMG":  (10.0, 250.0),
    "Resp": (0.1, 2.5),
    "Temp": (None, 1.0),
    "ACC":  (None, 10.0),
}


def _filter_signal(x: np.ndarray, kind: str, fs: int) -> np.ndarray:
    if kind not in _BANDPASS:
        return x
    low, high = _BANDPASS[kind]
    sos = _butter_bandpass(fs, low, high)
    if sos is None:
        return x
    return sosfiltfilt(sos, x, axis=0).astype(np.float32)


def _resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """Polyphase resampling from fs_in to fs_out (anti-aliased)."""
    if fs_in == fs_out:
        return x.astype(np.float32)
    g = gcd(fs_in, fs_out)
    up = fs_out // g
    down = fs_in // g
    y = resample_poly(x, up, down, axis=0)
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# Raw subject loader
# ---------------------------------------------------------------------------
def load_wesad_subject(
    root: str | Path,
    subject: str,
    modalities: Sequence[str] = DEFAULT_MODALITIES,
    target_fs: int = 64,
    filter_raw: bool = True,
) -> Dict[str, np.ndarray]:
    """Load, filter and resample a single WESAD subject's chest signals.

    Returns a dict with keys:
        signal : (N, len(modalities)) float32 at `target_fs`
        label  : (N,) int8    (original WESAD label codes)
    """
    root = Path(root)
    with open(root / subject / f"{subject}.pkl", "rb") as fh:
        raw = pickle.load(fh, encoding="latin1")

    chest = raw["signal"]["chest"]
    label_raw = np.asarray(raw["label"]).astype(np.int8)

    channels: List[np.ndarray] = []
    for m in modalities:
        if m in ("ACC_x", "ACC_y", "ACC_z"):
            idx = {"ACC_x": 0, "ACC_y": 1, "ACC_z": 2}[m]
            x = chest["ACC"][:, idx : idx + 1]
            kind = "ACC"
        else:
            x = chest[m]
            kind = m
        x = x.astype(np.float32)
        if filter_raw:
            x = _filter_signal(x, kind, CHEST_FS)
        channels.append(x)
    sig = np.concatenate(channels, axis=1)        # (T_raw, d)

    # polyphase resample signal
    sig_ds = _resample(sig, CHEST_FS, target_fs)

    # nearest-neighbour relabel at the resampled rate
    # (labels are piecewise-constant; exact mapping is the nearest sample)
    idx_ds = (np.arange(len(sig_ds)) * CHEST_FS / target_fs).astype(int)
    idx_ds = np.clip(idx_ds, 0, len(label_raw) - 1)
    label_ds = label_raw[idx_ds]

    return {"signal": sig_ds, "label": label_ds, "fs": target_fs,
            "subject": subject, "modalities": list(modalities)}


# ---------------------------------------------------------------------------
# Window extraction
# ---------------------------------------------------------------------------
@dataclass
class Window:
    x: np.ndarray            # (T, d)
    y: int                   # class
    subject: str
    t_start: int             # sample index of window start


def _extract_windows(
    signal: np.ndarray,
    label: np.ndarray,
    fs: int,
    window_sec: float,
    stride_sec: float,
    valid_labels: Sequence[int] = LABELS_3C,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    W = int(round(window_sec * fs))
    S = int(round(stride_sec * fs))
    xs, ys, ts = [], [], []
    N = len(signal)
    for start in range(0, N - W + 1, S):
        seg = label[start : start + W]
        if seg.size == 0:
            continue
        l = seg[0]
        if l not in valid_labels:
            continue
        if not np.all(seg == l):
            continue
        xs.append(signal[start : start + W])
        ys.append(int(l))
        ts.append(start)
    if not xs:
        return (
            np.empty((0, W, signal.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int8),
            np.empty((0,), dtype=np.int64),
        )
    return np.stack(xs), np.asarray(ys, dtype=np.int8), np.asarray(
        ts, dtype=np.int64
    )


def _extract_baseline(
    signal: np.ndarray,
    label: np.ndarray,
    fs: int,
    baseline_sec: float,
    position: str = "end",
) -> np.ndarray:
    """Return a single contiguous baseline slice (`label == LABEL_BASELINE`).

    position : 'start' | 'middle' | 'end'
               'end' is the preferred choice: the last `baseline_sec` seconds
               of the (20-min) baseline block, by which point the subject is
               fully acclimatised.  'start' often captures transient
               movement / stress from the experimental setup.
    """
    W = int(round(baseline_sec * fs))
    idx = np.where(label == LABEL_BASELINE)[0]
    if len(idx) < W:
        raise RuntimeError("not enough baseline samples")

    # find the longest contiguous run of LABEL_BASELINE
    diffs = np.diff(idx)
    boundaries = np.where(diffs != 1)[0]
    runs = []                                    # list of (start, end)
    s = idx[0]
    for bi in boundaries:
        e = idx[bi] + 1
        runs.append((s, e))
        s = idx[bi + 1]
    runs.append((s, idx[-1] + 1))
    runs = [r for r in runs if r[1] - r[0] >= W]
    if not runs:
        raise RuntimeError("no contiguous baseline run long enough")
    # pick the longest run
    runs.sort(key=lambda r: r[1] - r[0], reverse=True)
    s, e = runs[0]
    if position == "start":
        start = s
    elif position == "middle":
        start = s + ((e - s) - W) // 2
    else:                                        # 'end'
        start = e - W
    return signal[start : start + W].astype(np.float32)


# ---------------------------------------------------------------------------
# Full preprocessing pass (cached to disk)
# ---------------------------------------------------------------------------
def preprocess_all(
    raw_root: str | Path,
    cache_path: str | Path,
    modalities: Sequence[str] = DEFAULT_MODALITIES,
    target_fs: int = 64,
    window_sec: float = 60.0,
    stride_sec: float = 5.0,
    baseline_sec: float = 60.0,
    valid_labels: Sequence[int] = LABELS_3C,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """Preprocess all 15 subjects and cache the result."""
    raw_root = Path(raw_root)
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    all_X, all_y, all_subj, all_base = [], [], [], []
    subj_idx_of: Dict[str, int] = {}

    for si, s in enumerate(SUBJECTS):
        if verbose:
            print(f"[preprocess] subject {s} ({si + 1}/{len(SUBJECTS)})...")
        d = load_wesad_subject(
            raw_root, s, modalities=modalities, target_fs=target_fs
        )
        sig, lab, fs = d["signal"], d["label"], d["fs"]

        xs, ys, _ = _extract_windows(
            sig, lab, fs, window_sec, stride_sec, valid_labels
        )
        if len(xs) == 0:
            continue
        bl = _extract_baseline(sig, lab, fs, baseline_sec)

        all_X.append(xs)
        all_y.append(ys)
        all_subj.append(np.full(len(xs), si, dtype=np.int8))
        all_base.append(bl)
        subj_idx_of[s] = si

    X = np.concatenate(all_X)
    y = np.concatenate(all_y)
    subj = np.concatenate(all_subj)
    # baselines stacked along subject axis -> (n_subjects, T_b, d)
    baselines = np.stack(all_base)

    np.savez_compressed(
        cache_path,
        X=X,
        y=y,
        subj=subj,
        baselines=baselines,
        modalities=np.array(modalities),
        fs=target_fs,
        window_sec=window_sec,
        stride_sec=stride_sec,
        baseline_sec=baseline_sec,
        subjects=np.array(SUBJECTS),
    )
    if verbose:
        print(f"[preprocess] cached -> {cache_path}")
        print(f"            X={X.shape}, y={y.shape}, base={baselines.shape}")
    return {
        "X": X,
        "y": y,
        "subj": subj,
        "baselines": baselines,
        "fs": target_fs,
    }


# ---------------------------------------------------------------------------
# torch Dataset
# ---------------------------------------------------------------------------
LABEL_REMAP_3C = {LABEL_BASELINE: 0, LABEL_STRESS: 1, LABEL_AMUSE: 2}
LABEL_REMAP_2C = {
    LABEL_BASELINE: 0, LABEL_STRESS: 1, LABEL_AMUSE: 0
}


class WESADDataset(Dataset):
    """Subject-indexed WESAD window dataset.

    Parameters
    ----------
    cache_path : path to preprocessed .npz
    subjects   : list of subject indices (0..14) to include
    task       : '3class' or '2class'
    normalize  : if True, apply subject-level z-score before returning the
                 window (this does NOT affect the GIPS method, which does
                 its own gauge fixing; it helps naive baselines).
    """

    def __init__(
        self,
        cache_path: str | Path,
        subjects: Sequence[int],
        task: str = "3class",
        normalize: bool = False,
    ):
        data = np.load(cache_path, allow_pickle=False)
        self.subjects = list(subjects)
        mask = np.isin(data["subj"], np.asarray(self.subjects, dtype=np.int8))
        self.X = data["X"][mask]
        self.y_raw = data["y"][mask]
        self.subj = data["subj"][mask]
        self.baselines_all = data["baselines"]
        self.fs = int(data["fs"])
        self.modalities = list(data["modalities"])
        self.task = task
        self.normalize = normalize
        remap = LABEL_REMAP_3C if task == "3class" else LABEL_REMAP_2C
        self.y = np.array([remap[int(v)] for v in self.y_raw], dtype=np.int64)
        self.num_classes = 3 if task == "3class" else 2

        if normalize:
            # per-subject z-score computed from each subject's own baseline
            mu = self.baselines_all.mean(axis=1)              # (n_subj, d)
            sd = self.baselines_all.std(axis=1) + 1e-5
            self._mu, self._sd = mu, sd
        else:
            self._mu = self._sd = None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].astype(np.float32)
        y = int(self.y[idx])
        s = int(self.subj[idx])
        base = self.baselines_all[s].astype(np.float32)
        if self.normalize:
            x = (x - self._mu[s]) / self._sd[s]
            base = (base - self._mu[s]) / self._sd[s]
        return (
            torch.from_numpy(x),
            torch.from_numpy(base),
            torch.tensor(y, dtype=torch.long),
            torch.tensor(s, dtype=torch.long),
        )


# ---------------------------------------------------------------------------
# Convenience CLI
# ---------------------------------------------------------------------------
def _cli():
    import argparse
    p = argparse.ArgumentParser("WESAD preprocessing")
    p.add_argument("--raw", type=str, default="data/raw/WESAD")
    p.add_argument(
        "--out", type=str, default="data/processed/wesad_cache.npz"
    )
    p.add_argument("--fs", type=int, default=64)
    p.add_argument("--window", type=float, default=60.0)
    p.add_argument("--stride", type=float, default=5.0)
    p.add_argument("--baseline", type=float, default=60.0)
    p.add_argument(
        "--modalities", type=str, nargs="+",
        default=list(DEFAULT_MODALITIES),
    )
    a = p.parse_args()
    preprocess_all(
        a.raw, a.out,
        modalities=a.modalities,
        target_fs=a.fs,
        window_sec=a.window,
        stride_sec=a.stride,
        baseline_sec=a.baseline,
    )


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    _cli()
