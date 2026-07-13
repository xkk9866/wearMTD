"""
Physiological preservation loss for PC-SST.

A subject-style transport that *destroys* the physiological content of the
signal can game the classifier (especially when combined with the
disentanglement loss).  We therefore add a soft regulariser ``L_phy`` that
penalises the transport for damaging the *protected bands* of each modality:

    * ECG  -- 0.5 - 40 Hz (cardiac fundamental + harmonics, R-peak shape)
    * EDA  -- 0.0 - 0.5  Hz (slow tonic dynamics)
    * Resp -- 0.1 - 0.5  Hz (respiratory cycle)
    * EMG / ACC -- the full band; here we just penalise total-power drift.

The loss has two terms:

    L_phy = || log PSD_protected(x) - log PSD_protected(T(x)) ||_1
          + alpha_rpeak * mean_{r in R(x)} | x_r - T(x)_r |   (ECG only)

The second term is optional (``rpeak_alpha=0`` disables it) and uses R-peak
locations *detected on the original signal*; those locations are constants
in the autograd graph so the penalty stays differentiable in ``T(x)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


# Per-modality protected band(s).  Bands are (low_hz, high_hz, weight).
_PROTECTED_BANDS: Dict[str, List[Tuple[float, float, float]]] = {
    "ECG":  [(0.5, 5.0, 1.0), (5.0, 15.0, 1.0), (15.0, 40.0, 0.5)],
    "EDA":  [(0.0, 0.05, 1.0), (0.05, 0.5, 1.0)],
    "Resp": [(0.1, 0.5, 1.0)],
    "EMG":  [(10.0, 50.0, 0.5), (50.0, 150.0, 0.5)],
    "Temp": [(0.0, 0.05, 1.0)],
    "ACC":  [(0.0, 5.0, 0.5), (5.0, 10.0, 0.5)],
}


# ---------------------------------------------------------------------------
# Differentiable Welch-style log-PSD
# ---------------------------------------------------------------------------
def _hann(n: int, device, dtype) -> Tensor:
    return torch.hann_window(n, periodic=False, device=device, dtype=dtype)


def differentiable_logpsd(x: Tensor, fs: int,
                          n_fft: int = 512,
                          hop: Optional[int] = None,
                          eps: float = 1e-8) -> Tuple[Tensor, Tensor]:
    """Differentiable log-PSD via STFT averaging.

    Parameters
    ----------
    x     : (B, T, d) -- batch, time, channel
    fs    : sample rate (Hz)
    n_fft : window length for STFT
    hop   : hop length; defaults to n_fft // 2

    Returns
    -------
    (logpsd, freqs)
        logpsd: (B, F, d)  log(|X|^2 + eps), averaged over STFT frames
        freqs : (F,)       Hz axis
    """
    B, T, d = x.shape
    if hop is None:
        hop = max(1, n_fft // 2)
    if T < n_fft:
        # Pad to at least one frame
        pad = n_fft - T
        x = F.pad(x.transpose(1, 2), (0, pad)).transpose(1, 2)
        T = x.shape[1]
    win = _hann(n_fft, x.device, x.dtype)
    x_bd = x.permute(0, 2, 1).reshape(B * d, T)
    spec = torch.stft(x_bd, n_fft=n_fft, hop_length=hop,
                      win_length=n_fft, window=win,
                      center=True, return_complex=True, normalized=True)
    psd = (spec.real ** 2 + spec.imag ** 2)        # (B*d, F, frames)
    psd_mean = psd.mean(dim=-1)                     # (B*d, F)
    psd_mean = psd_mean.view(B, d, -1).transpose(1, 2)  # (B, F, d)
    logpsd = torch.log(psd_mean + eps)
    F_bins = logpsd.shape[1]
    freqs = torch.linspace(0, fs / 2, F_bins, device=x.device, dtype=x.dtype)
    return logpsd, freqs


def _band_mask(freqs: Tensor, bands: List[Tuple[float, float, float]]) -> Tensor:
    """Return a (F,) weight mask for the requested bands.  Frequencies in
    multiple bands have their weights summed."""
    mask = torch.zeros_like(freqs)
    for lo, hi, w in bands:
        m = ((freqs >= lo) & (freqs < hi)).to(freqs.dtype) * float(w)
        mask = mask + m
    return mask


# ---------------------------------------------------------------------------
# PSD preservation loss
# ---------------------------------------------------------------------------
def psd_preservation_loss(
    x: Tensor,
    x_tilde: Tensor,
    modalities: Sequence[str],
    fs: int,
    n_fft: int = 512,
    extra_bands: Optional[Dict[str, List[Tuple[float, float, float]]]] = None,
    margin: float = 0.0,
) -> Tensor:
    """``|| log PSD(x) - log PSD(T(x)) ||_1`` restricted to protected bands.

    When ``margin > 0`` the L1 deviation is hinge-thresholded:
    ``ReLU(|delta log PSD| - margin)``.  This soft-margin variant lets the
    transport drift inside a "physiologically plausible" tube without
    being penalised, which empirically lets the model use the transport
    flexibility while still preventing arbitrary destruction of the
    band power.
    """
    if x.shape != x_tilde.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {x_tilde.shape}")
    bands_table = dict(_PROTECTED_BANDS)
    if extra_bands:
        bands_table.update(extra_bands)

    lp_x, freqs = differentiable_logpsd(x, fs, n_fft=n_fft)
    lp_t, _ = differentiable_logpsd(x_tilde, fs, n_fft=n_fft)

    losses = []
    weights = []
    for i, m in enumerate(modalities):
        bands_key = m if m in bands_table else (
            "ACC" if m.startswith("ACC") else m)
        bands = bands_table.get(bands_key, [(0.0, fs / 2, 0.1)])
        mask = _band_mask(freqs, bands)        # (F,)
        if mask.sum() <= 0:
            continue
        diff = (lp_x[..., i] - lp_t[..., i]).abs()   # (B, F)
        if margin and margin > 0:
            diff = torch.relu(diff - float(margin))
        w = mask.unsqueeze(0)                        # (1, F)
        losses.append((diff * w).sum(dim=-1) / w.sum().clamp_min(1e-6))
        weights.append(1.0)
    if not losses:
        return x.new_zeros(())
    return torch.stack(losses, dim=0).mean()


# ---------------------------------------------------------------------------
# Optional R-peak preservation (ECG only)
# ---------------------------------------------------------------------------
def _detect_r_peaks(ecg: np.ndarray, fs: int) -> np.ndarray:
    """Lightweight numpy R-peak detector.  Returns peak sample indices.
    Used only for the optional R-peak preservation term -- accuracy is not
    critical because we only need a stable set of "important" samples."""
    if len(ecg) < fs:
        return np.zeros(0, dtype=np.int64)
    try:
        import neurokit2 as nk  # type: ignore
        sig, _ = nk.ecg_process(ecg.astype(np.float64), sampling_rate=fs)
        idx = np.where(sig["ECG_R_Peaks"].values == 1)[0]
        return idx.astype(np.int64)
    except Exception:
        d = np.diff(ecg.astype(np.float64))
        thr = d.std() * 1.5
        idx = np.where(d > thr)[0]
        if len(idx) > 1:
            keep = [int(idx[0])]
            min_gap = int(0.4 * fs)  # >= 150 bpm cutoff
            for k in idx[1:]:
                if int(k) - keep[-1] >= min_gap:
                    keep.append(int(k))
            idx = np.asarray(keep, dtype=np.int64)
        return idx


def rpeak_preservation_loss(
    x: Tensor,
    x_tilde: Tensor,
    modalities: Sequence[str],
    fs: int,
    ecg_channel: Optional[int] = None,
    max_peaks_per_window: int = 32,
) -> Tensor:
    """``mean_{r in R(x)} | x_r - T(x)_r |`` on the ECG channel.  Returns 0 if
    no ECG modality is present.  R-peak locations are computed on a
    *detached* copy of ``x`` so they don't introduce gradients."""
    if ecg_channel is None:
        try:
            ecg_channel = list(modalities).index("ECG")
        except ValueError:
            return x.new_zeros(())

    B, T, d = x.shape
    losses = []
    x_detached = x[..., ecg_channel].detach().cpu().numpy()
    for b in range(B):
        idx = _detect_r_peaks(x_detached[b], fs)
        if len(idx) == 0:
            continue
        if len(idx) > max_peaks_per_window:
            keep = np.linspace(0, len(idx) - 1, max_peaks_per_window).astype(int)
            idx = idx[keep]
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=x.device)
        a = x[b, idx_t, ecg_channel]
        b_ = x_tilde[b, idx_t, ecg_channel]
        losses.append((a - b_).abs().mean())
    if not losses:
        return x.new_zeros(())
    return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# Combined L_phy
# ---------------------------------------------------------------------------
@dataclass
class PhyLossConfig:
    psd_weight: float = 1.0
    rpeak_weight: float = 0.0
    n_fft: int = 512
    psd_margin: float = 0.0  # 0 = legacy strict L1; >0 = soft hinge


def phy_loss(x: Tensor, x_tilde: Tensor, modalities: Sequence[str],
             fs: int, cfg: Optional[PhyLossConfig] = None) -> Tensor:
    cfg = cfg or PhyLossConfig()
    total = x.new_zeros(())
    if cfg.psd_weight > 0:
        total = total + cfg.psd_weight * psd_preservation_loss(
            x, x_tilde, modalities, fs,
            n_fft=cfg.n_fft, margin=cfg.psd_margin)
    if cfg.rpeak_weight > 0:
        total = total + cfg.rpeak_weight * rpeak_preservation_loss(
            x, x_tilde, modalities, fs)
    return total
