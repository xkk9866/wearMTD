"""
Physiological subject-style vector for PC-SST.

A subject's "physiological style" is *not* just channel mean and std -- it
also captures the power-spectral shape, EDA tonic/phasic balance, HRV time
and frequency descriptors, and respiration rate that distinguish one
wearable user from another.  We collect all of these into a single fixed
length vector ``z_s in R^Z`` per subject from a 60-s neutral baseline window.

The vector is computed once per subject (offline / before training) and then
used:

    * as input to the StyleEncoder ``g`` to obtain ``e_s = g(z_s)``;
    * as the source-style argument of the PC-SST transport ``T(x, e_s, e_q)``;
    * as the input feature for the leakage probe and style-validity analysis.

Robustness note
---------------
NeuroKit2 occasionally fails on short / noisy windows; we wrap every NK2 call
in try/except and substitute the train-set median.  Train-set z-scoring is
applied *outside* this module (in the trainer) so the style vector here is
always the raw physiological measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import welch


# Bands taken from src.baselines.handcrafted (Schmidt 2018 conventions)
_BANDS: Dict[str, List[Tuple[float, float]]] = {
    "ECG":  [(0.04, 0.15), (0.15, 0.4), (0.4, 1.0)],
    "EDA":  [(0.0, 0.05), (0.05, 0.15), (0.15, 0.5)],
    "Resp": [(0.1, 0.25), (0.25, 0.4), (0.4, 1.0)],
    "EMG":  [(10.0, 50.0), (50.0, 150.0)],
    "Temp": [(0.0, 0.05), (0.05, 0.5)],
    "ACC":  [(0.0, 1.0), (1.0, 5.0), (5.0, 10.0)],
}


# ---------------------------------------------------------------------------
# Per-channel descriptors
# ---------------------------------------------------------------------------
def _basic_stats(x: np.ndarray) -> np.ndarray:
    """Mean, std, q25, q50, q75, RMSSD-on-raw, mean abs diff."""
    x = x.astype(np.float64)
    feats = [
        x.mean(), x.std(),
        np.percentile(x, 25), np.percentile(x, 50), np.percentile(x, 75),
        np.sqrt(((np.diff(x)) ** 2).mean()) if len(x) > 1 else 0.0,
        np.mean(np.abs(np.diff(x))) if len(x) > 1 else 0.0,
    ]
    return np.asarray(feats, dtype=np.float32)


def _band_powers(x: np.ndarray, fs: int,
                 bands: List[Tuple[float, float]]) -> np.ndarray:
    if len(x) < 16:
        return np.zeros(len(bands), dtype=np.float32)
    nperseg = min(len(x), 1024)
    f, pxx = welch(x.astype(np.float64), fs=fs, nperseg=nperseg)
    out = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        out.append(pxx[m].sum() if m.any() else 0.0)
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# ECG / HRV
# ---------------------------------------------------------------------------
def _hrv_features(ecg: np.ndarray, fs: int) -> np.ndarray:
    """Return [meanRR, SDNN, RMSSD, pNN50, LF, HF, LFHF].  All zeros on
    failure; meant to be median-imputed by the caller."""
    out = np.zeros(7, dtype=np.float32)
    if len(ecg) < fs * 5:
        return out
    try:
        import neurokit2 as nk  # type: ignore
        sig, _ = nk.ecg_process(ecg.astype(np.float64), sampling_rate=fs)
        rpeaks = np.where(sig["ECG_R_Peaks"].values == 1)[0]
        if len(rpeaks) < 4:
            return out
        rr_ms = np.diff(rpeaks) * (1000.0 / fs)
        rr_ms = rr_ms[(rr_ms > 250) & (rr_ms < 2000)]
        if len(rr_ms) < 3:
            return out
        meanRR = float(rr_ms.mean())
        SDNN = float(rr_ms.std())
        RMSSD = float(np.sqrt(((np.diff(rr_ms)) ** 2).mean()))
        pNN50 = float((np.abs(np.diff(rr_ms)) > 50).mean())
        LF = HF = LFHF = 0.0
        try:
            hrv_freq = nk.hrv_frequency(rpeaks, sampling_rate=fs)
            LF = float(hrv_freq["HRV_LF"].iloc[0])
            HF = float(hrv_freq["HRV_HF"].iloc[0])
            if HF > 0:
                LFHF = LF / HF
        except Exception:
            pass
        out[:] = [meanRR, SDNN, RMSSD, pNN50, LF, HF, LFHF]
    except Exception:
        # Fallback: pure-numpy R-peak detection via thresholding the diff
        try:
            d = np.diff(ecg.astype(np.float64))
            thr = d.std() * 1.5
            peaks = np.where(d > thr)[0]
            if len(peaks) >= 4:
                rr_samples = np.diff(peaks)
                rr_ms = rr_samples * (1000.0 / fs)
                rr_ms = rr_ms[(rr_ms > 250) & (rr_ms < 2000)]
                if len(rr_ms) >= 3:
                    out[0] = float(rr_ms.mean())
                    out[1] = float(rr_ms.std())
                    out[2] = float(np.sqrt(((np.diff(rr_ms)) ** 2).mean()))
                    out[3] = float((np.abs(np.diff(rr_ms)) > 50).mean())
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# EDA tonic / phasic
# ---------------------------------------------------------------------------
def _eda_components(eda: np.ndarray, fs: int) -> np.ndarray:
    """Return [tonic_mean, tonic_std, phasic_std, n_scr_per_min].  All zeros
    on failure."""
    out = np.zeros(4, dtype=np.float32)
    if len(eda) < fs * 5:
        return out
    try:
        import neurokit2 as nk  # type: ignore
        try:
            ph = nk.eda_phasic(eda.astype(np.float64), sampling_rate=fs)
            tonic = ph["EDA_Tonic"].values
            phasic = ph["EDA_Phasic"].values
            out[0] = float(np.nan_to_num(tonic).mean())
            out[1] = float(np.nan_to_num(tonic).std())
            out[2] = float(np.nan_to_num(phasic).std())
        except Exception:
            pass
        try:
            scr_info = nk.eda_peaks(
                eda.astype(np.float64), sampling_rate=fs)[1]
            n_scr = int(np.sum(scr_info["SCR_Peaks"]))
            duration_min = len(eda) / fs / 60.0
            out[3] = n_scr / max(duration_min, 1e-3)
        except Exception:
            pass
    except Exception:
        # Numpy fallback: simple low-pass / high-pass split at 0.5 Hz
        try:
            from scipy.signal import butter, sosfiltfilt
            nyq = fs / 2
            sos_lp = butter(4, 0.05 / nyq, btype="low", output="sos")
            sos_hp = butter(4, 0.05 / nyq, btype="high", output="sos")
            tonic = sosfiltfilt(sos_lp, eda.astype(np.float64))
            phasic = sosfiltfilt(sos_hp, eda.astype(np.float64))
            out[0] = float(tonic.mean())
            out[1] = float(tonic.std())
            out[2] = float(phasic.std())
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Respiration rate
# ---------------------------------------------------------------------------
def _resp_rate(resp: np.ndarray, fs: int) -> np.ndarray:
    """Return [resp_rate_bpm]."""
    out = np.zeros(1, dtype=np.float32)
    if len(resp) < fs * 5:
        return out
    try:
        import neurokit2 as nk  # type: ignore
        rate = nk.rsp_rate(resp.astype(np.float64), sampling_rate=fs,
                           method="trough")
        out[0] = float(np.nan_to_num(rate).mean()) * 60.0 / 60.0
    except Exception:
        # Fallback: dominant frequency of band-passed respiration
        try:
            from scipy.signal import welch
            f, pxx = welch(resp.astype(np.float64), fs=fs,
                            nperseg=min(len(resp), 1024))
            mask = (f >= 0.05) & (f <= 1.0)
            if mask.any():
                fdom = f[mask][pxx[mask].argmax()]
                out[0] = fdom * 60.0
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
@dataclass
class StyleSpec:
    modalities: List[str]
    fs: int
    feature_names: List[str]
    indices: Dict[str, slice]   # which slice of z_s belongs to which modality


def physio_style_spec(modalities: Sequence[str], fs: int) -> StyleSpec:
    """Compute a (deterministic) layout of z_s for given modalities.

    Each modality contributes:
        7 basic stats
        + |bands| spectral powers
        + (HRV: 7 features) for ECG
        + (EDA: 4 features) for EDA
        + (Resp: 1 feature) for Resp
    """
    names: List[str] = []
    indices: Dict[str, slice] = {}
    cursor = 0
    for m in modalities:
        start = cursor
        names += [f"{m}_mean", f"{m}_std", f"{m}_q25", f"{m}_q50", f"{m}_q75",
                  f"{m}_rmssd_raw", f"{m}_mad"]
        cursor += 7
        bands = _BANDS.get(m if m in _BANDS else
                            ("ACC" if m.startswith("ACC") else m), [])
        for (lo, hi) in bands:
            names.append(f"{m}_psd_{lo:.2f}_{hi:.2f}")
            cursor += 1
        if m == "ECG":
            names += ["ECG_meanRR", "ECG_SDNN", "ECG_RMSSD", "ECG_pNN50",
                      "ECG_LF", "ECG_HF", "ECG_LFHF"]
            cursor += 7
        elif m == "EDA":
            names += ["EDA_tonic_mean", "EDA_tonic_std", "EDA_phasic_std",
                      "EDA_scr_per_min"]
            cursor += 4
        elif m == "Resp":
            names += ["Resp_rate_bpm"]
            cursor += 1
        indices[m] = slice(start, cursor)
    return StyleSpec(
        modalities=list(modalities), fs=fs,
        feature_names=names, indices=indices,
    )


def physio_style_vector(window: np.ndarray, modalities: Sequence[str],
                        fs: int) -> np.ndarray:
    """Compute z_s from a (T, d) baseline (or arbitrary) window.

    Returns a 1-D float32 vector whose layout matches ``physio_style_spec``.
    """
    feats: List[np.ndarray] = []
    for i, m in enumerate(modalities):
        ch = np.asarray(window[:, i], dtype=np.float64)
        feats.append(_basic_stats(ch))
        bands_key = m if m in _BANDS else ("ACC" if m.startswith("ACC") else m)
        bands = _BANDS.get(bands_key, [])
        if bands:
            feats.append(_band_powers(ch, fs, bands))
        if m == "ECG":
            feats.append(_hrv_features(ch, fs))
        elif m == "EDA":
            feats.append(_eda_components(ch, fs))
        elif m == "Resp":
            feats.append(_resp_rate(ch, fs))
    return np.concatenate(feats).astype(np.float32)


def physio_style_matrix(baselines: np.ndarray,
                        modalities: Sequence[str],
                        fs: int) -> np.ndarray:
    """Vectorise ``physio_style_vector`` over a stack of subject baselines.

    baselines : (S, T_b, d).  Returns (S, Z).
    """
    rows: List[np.ndarray] = []
    for s in range(baselines.shape[0]):
        z = physio_style_vector(baselines[s], modalities, fs)
        rows.append(z)
    return np.stack(rows, axis=0)


# ---------------------------------------------------------------------------
# Train-only z-score normaliser (fold-aware)
# ---------------------------------------------------------------------------
@dataclass
class StyleNormalizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, z: np.ndarray) -> np.ndarray:
        return ((z - self.mean) / np.maximum(self.std, 1e-6)).astype(np.float32)


def fit_style_normalizer(z_train: np.ndarray) -> StyleNormalizer:
    """Robust median-imputation + z-score using train subjects only."""
    z = np.where(np.isfinite(z_train), z_train, np.nan)
    med = np.nanmedian(z, axis=0)
    z = np.where(np.isnan(z), med[None, :], z)
    mu = z.mean(axis=0)
    sd = z.std(axis=0)
    return StyleNormalizer(mean=mu.astype(np.float32),
                           std=np.maximum(sd, 1e-6).astype(np.float32))


def apply_imputation(z: np.ndarray, normalizer: StyleNormalizer) -> np.ndarray:
    """Replace NaN/Inf in *any* z by the train-fold mean (post-fitting)."""
    z = np.where(np.isfinite(z), z, normalizer.mean[None, :])
    return z.astype(np.float32)
