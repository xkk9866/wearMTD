"""
Style-transport validity analysis.

For PC-SST to be defensible we must show that ``T(x)`` is *physiologically
plausible* and *style-shifted in the right direction*.  This module
provides the building blocks; ``experiments/style_validity.py`` wires them
into a full report.

What we measure
---------------
1. **Per-band PSD divergence** between ``x`` and ``T(x)``.  Should be small
   inside the protected bands listed in :mod:`src.method.phy_loss`.
2. **EDA tonic / phasic preservation** -- mean/std drift between ``x`` and
   ``T(x)``.  Big drift signals that PC-SST broke the slow autonomic
   dynamics.
3. **HRV RMSSD shift** -- compares R-peak inter-beat intervals before and
   after transport.
4. **Respiration rate shift** in BPM.
5. **Style-embedding visualisation** -- UMAP / t-SNE of ``e_s`` for both
   the original and the transported subjects.  ``T(x)`` should land near
   the *target* subject's cluster, with the affect labels still
   well-separated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import welch

from src.method.phy_loss import _PROTECTED_BANDS
from src.method.style import _eda_components, _hrv_features, _resp_rate


# ---------------------------------------------------------------------------
# PSD-divergence
# ---------------------------------------------------------------------------
def per_band_psd_divergence(x: np.ndarray, x_tilde: np.ndarray,
                            modalities: Sequence[str], fs: int,
                            n_per_seg: int = 256) -> Dict[str, Dict[str, float]]:
    """Return ``{modality: {band_label: |log P(x) - log P(T(x))|_1}}``.

    Inputs may be (T, d) or (B, T, d); per-batch values are averaged.
    """
    if x.ndim == 2:
        x = x[None]; x_tilde = x_tilde[None]
    B, T, d = x.shape
    out: Dict[str, Dict[str, float]] = {}
    for ci, m in enumerate(modalities):
        bands = _PROTECTED_BANDS.get(
            m if m in _PROTECTED_BANDS else (
                "ACC" if m.startswith("ACC") else m), [])
        if not bands:
            continue
        per_band: Dict[str, List[float]] = {f"{lo:.2f}-{hi:.2f}Hz": []
                                              for (lo, hi, _) in bands}
        for b in range(B):
            f1, p1 = welch(x[b, :, ci], fs=fs, nperseg=min(T, n_per_seg))
            f2, p2 = welch(x_tilde[b, :, ci], fs=fs, nperseg=min(T, n_per_seg))
            lp1 = np.log(p1 + 1e-8); lp2 = np.log(p2 + 1e-8)
            for (lo, hi, _) in bands:
                m1 = (f1 >= lo) & (f1 < hi)
                if not m1.any():
                    continue
                d1 = np.abs(lp1[m1] - lp2[m1]).mean()
                per_band[f"{lo:.2f}-{hi:.2f}Hz"].append(float(d1))
        out[m] = {k: float(np.mean(v) if v else 0.0)
                   for k, v in per_band.items()}
    return out


# ---------------------------------------------------------------------------
# EDA / HRV / RespRate preservation
# ---------------------------------------------------------------------------
def eda_preservation(x: np.ndarray, x_tilde: np.ndarray,
                     modalities: Sequence[str], fs: int) -> Dict[str, float]:
    if "EDA" not in modalities:
        return {}
    ci = list(modalities).index("EDA")
    if x.ndim == 2:
        x = x[None]; x_tilde = x_tilde[None]
    diffs = []
    for b in range(x.shape[0]):
        a = _eda_components(x[b, :, ci], fs)
        c = _eda_components(x_tilde[b, :, ci], fs)
        diffs.append(np.abs(a - c))
    diffs = np.stack(diffs, axis=0).mean(axis=0)
    return {
        "tonic_mean_shift": float(diffs[0]),
        "tonic_std_shift": float(diffs[1]),
        "phasic_std_shift": float(diffs[2]),
        "scr_per_min_shift": float(diffs[3]),
    }


def hrv_preservation(x: np.ndarray, x_tilde: np.ndarray,
                     modalities: Sequence[str], fs: int) -> Dict[str, float]:
    if "ECG" not in modalities:
        return {}
    ci = list(modalities).index("ECG")
    if x.ndim == 2:
        x = x[None]; x_tilde = x_tilde[None]
    diffs = []
    for b in range(x.shape[0]):
        a = _hrv_features(x[b, :, ci], fs)
        c = _hrv_features(x_tilde[b, :, ci], fs)
        diffs.append(np.abs(a - c))
    diffs = np.stack(diffs, axis=0).mean(axis=0)
    return {
        "meanRR_shift_ms": float(diffs[0]),
        "SDNN_shift_ms": float(diffs[1]),
        "RMSSD_shift_ms": float(diffs[2]),
        "pNN50_shift": float(diffs[3]),
        "LF_shift": float(diffs[4]),
        "HF_shift": float(diffs[5]),
        "LFHF_shift": float(diffs[6]),
    }


def resprate_preservation(x: np.ndarray, x_tilde: np.ndarray,
                          modalities: Sequence[str], fs: int) -> Dict[str, float]:
    if "Resp" not in modalities:
        return {}
    ci = list(modalities).index("Resp")
    if x.ndim == 2:
        x = x[None]; x_tilde = x_tilde[None]
    diffs = []
    for b in range(x.shape[0]):
        a = _resp_rate(x[b, :, ci], fs)
        c = _resp_rate(x_tilde[b, :, ci], fs)
        diffs.append(np.abs(a - c))
    diffs = np.stack(diffs, axis=0).mean(axis=0)
    return {"resp_rate_shift_bpm": float(diffs[0])}


# ---------------------------------------------------------------------------
# Style embedding visualisation
# ---------------------------------------------------------------------------
def project_2d(z: np.ndarray, method: str = "umap",
               seed: int = 0) -> np.ndarray:
    """Project (N, d) embeddings to (N, 2) for plotting.

    Tries UMAP first, falls back to scikit-learn t-SNE if UMAP isn't
    installed, then to PCA if t-SNE also fails.
    """
    if method.lower() == "umap":
        try:
            import umap  # type: ignore
            reducer = umap.UMAP(n_components=2, random_state=seed,
                                n_neighbors=10, min_dist=0.3)
            return reducer.fit_transform(z)
        except Exception:
            pass
    try:
        from sklearn.manifold import TSNE
        ts = TSNE(n_components=2, random_state=seed,
                  perplexity=min(30, max(5, len(z) // 4)),
                  init="pca", learning_rate="auto")
        return ts.fit_transform(z)
    except Exception:
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=seed).fit_transform(z)


# ---------------------------------------------------------------------------
# Top-level summary
# ---------------------------------------------------------------------------
@dataclass
class StyleValiditySummary:
    psd: Dict[str, Dict[str, float]]
    eda: Dict[str, float]
    hrv: Dict[str, float]
    resp: Dict[str, float]


def summarise_validity(x: np.ndarray, x_tilde: np.ndarray,
                       modalities: Sequence[str],
                       fs: int) -> StyleValiditySummary:
    return StyleValiditySummary(
        psd=per_band_psd_divergence(x, x_tilde, modalities, fs),
        eda=eda_preservation(x, x_tilde, modalities, fs),
        hrv=hrv_preservation(x, x_tilde, modalities, fs),
        resp=resprate_preservation(x, x_tilde, modalities, fs),
    )
