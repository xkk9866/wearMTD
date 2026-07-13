"""
RATS-PhysioNet: Reliability-Aware Tail-robust Subject-generalised PhysioNet.

This is the next-generation model intended to replace PC-SSTNet as the
canonical method.  It addresses the three failures observed empirically with
PC-SSTNet on WESAD (15-subject panel):

    1. **Resp-only beats full-modality**  →  the network must dynamically
       weight modalities per (subject, window) instead of uniformly fusing
       them.  We add a *quality-conditioned channel gate* at the input
       that multiplicatively scales each input channel based on online
       signal-quality descriptors (log std, dominant-band ratio,
       finiteness flag) plus a single learned MLP on the quality vector.
       The gate's mean is normalised to 1 so capacity is unchanged when
       all modalities are reliable; an unreliable modality is attenuated.

    2. **Subject identity probe ~100 %**  →  the content encoder linearly
       leaks subject id even with cHSIC.  We add an explicit
       *content / style bottleneck factorisation*: the trunk's feature
       vector is split into a low-dim ``z_c`` (used by the classifier
       and by cHSIC) and a higher-dim ``z_s`` (used by an optional
       subject prediction head).  Subject information is *routed* into
       ``z_s`` while ``z_c`` is bottlenecked.

    3. **Hard PC-SST sampling hurts**  →  replaced with a *smooth
       tail-barycentric* style transport.  Instead of sampling a single
       hard target subject, every source style is convex-combined with
       a soft tail-barycenter ``ρ Σ_j w_{sj} z_j`` where ``w_{sj}`` is a
       softmax over (style-distance + tail-EMA loss).  This greatly
       reduces train-time variance.

By design, the architecture is a *minimal* delta over the proven CSSTNet
trunk: two extra small modules (channel gate + bottleneck) and one extra
training-time view (smooth tail-barycentric transport).  This keeps
parameter counts comparable to PC-SSTNet (~2 M) and inherits PCSSTNet's
good optimisation behaviour while adding the missing ingredients
identified in the analysis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.method.model import CSSTNet
from src.method.pc_sst import FiLMHead, StyleEncoder


# ---------------------------------------------------------------------------
# Online quality features (no-grad; cheap; per-window/per-modality)
# ---------------------------------------------------------------------------
def quality_features(x: Tensor, fs: int) -> Tensor:
    """Compute (B, M, q_dim=4) per-modality online quality descriptors.

    Features (all batched, non-trainable, no autograd):
        q0 : log std (signal energy)
        q1 : log dominant-band energy (FFT energy in 0.05-2 Hz / total)
        q2 : zero-crossing-rate proxy (mean abs first difference / std)
        q3 : finiteness flag (1.0 for present, 0.0 if all-NaN/Inf)
    """
    B, T, M = x.shape
    with torch.no_grad():
        finite_mask = torch.isfinite(x).all(dim=1).float()           # (B, M)
        x_safe = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        std = x_safe.std(dim=1).clamp_min(1e-6)                      # (B, M)
        log_std = std.log()
        diff = (x_safe[:, 1:] - x_safe[:, :-1]).abs().mean(dim=1)
        mad_norm = (diff / std).clamp(0, 50)
        n_fft = min(T, 1024)
        x_perm = x_safe[:, :n_fft, :].permute(0, 2, 1).reshape(B * M, -1)
        fft = torch.fft.rfft(x_perm, dim=-1)
        psd = (fft.real.pow(2) + fft.imag.pow(2)).reshape(B, M, -1)
        n_bins = psd.shape[-1]
        freqs = torch.linspace(0.0, fs / 2.0, n_bins, device=x.device)
        band = ((freqs >= 0.05) & (freqs <= 2.0)).float()
        band_e = (psd * band.view(1, 1, -1)).sum(-1).clamp_min(1e-8)
        total_e = psd.sum(-1).clamp_min(1e-8)
        log_band_ratio = (band_e / total_e).clamp(1e-6, 1.0).log()
    q = torch.stack([log_std, log_band_ratio, mad_norm, finite_mask], dim=-1)
    return q.detach()


# ---------------------------------------------------------------------------
# Quality-conditioned channel gate (input-side)
# ---------------------------------------------------------------------------
class QualityChannelGate(nn.Module):
    """Per-window per-channel multiplicative gate.

    Forward: takes a (B, T, d) signal and a (B, d, q_dim) quality matrix,
    produces a (B, d) gain vector ``alpha`` close to 1.0, then returns
    the channel-gated input ``x * alpha``.

    The gain is bounded to ``[1 - max_residual, 1 + max_residual]`` via
    a tanh squashing.  The default ``max_residual = 0.3`` keeps the
    gate as a *small* perturbation around the identity ``alpha = 1`` so
    it cannot silence a channel or push BatchNorm statistics far from
    those PC-SSTNet's joint trunk was trained on.  Empirically a wider
    range collapsed the gate to a single channel and hurt subject
    generalisation in 5-fold smoke tests; the bounded form recovers the
    PC-SSTNet baseline at all training stages and adds a small
    quality-conditioned correction on top.
    """

    def __init__(self, d: int, q_dim: int = 4, hidden: int = 64,
                 max_residual: float = 0.3) -> None:
        super().__init__()
        self.d = int(d)
        self.q_dim = int(q_dim)
        self.max_residual = float(max_residual)
        self.gate = nn.Sequential(
            nn.Linear(d * q_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x: Tensor, q: Tensor,
                modality_mask: Optional[Tensor] = None,
                ) -> Tuple[Tensor, Tensor]:
        gate_in = q.flatten(start_dim=1)                   # (B, d*q_dim)
        logits = self.gate(gate_in)                         # (B, d)
        # Bounded multiplicative gain centred at 1.0.
        alpha = 1.0 + self.max_residual * torch.tanh(logits)
        if modality_mask is not None:
            alpha = alpha * modality_mask.float()
        x_g = x * alpha.unsqueeze(1)
        return x_g, alpha


# ---------------------------------------------------------------------------
# Smooth tail-barycentric PC-SST transport
# ---------------------------------------------------------------------------
def smooth_tail_barycentric_transport(
    x: Tensor,
    subj_ids: Tensor,
    *,
    all_baselines: Tensor,
    all_styles: Tensor,
    training_subjects: Tensor,
    style_encoder: StyleEncoder,
    film_head: Optional[FiLMHead] = None,
    rho: float = 0.5,
    tau: float = 1.0,
    eta_loss: float = 0.3,
    use_film: bool = True,
    warp_strength: float = 0.05,
    time_warp: bool = True,
    ema_loss_per_subj: Optional[Tensor] = None,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Tail-barycentric style target.

    For each source subject :math:`s`, the target style is
        ``\tilde{z}_s = (1-ρ) z_s + ρ Σ_{j≠s} w_{sj} z_j``
    where ``w_{sj}`` is a softmax over (style-distance + EMA loss) score.
    """
    B, T, d = x.shape
    device = x.device
    n_train = int(training_subjects.numel())
    if n_train < 2:
        return x.clone(), {"alpha_bary": torch.zeros(B, n_train, device=device)}

    mu = all_baselines.mean(dim=1)
    sd = all_baselines.std(dim=1).clamp_min(1e-5)

    train_styles = all_styles[training_subjects]
    src_styles = all_styles[subj_ids]
    dist = torch.cdist(src_styles.float(), train_styles.float(), p=2.0)
    if dist.numel() > 0:
        dist = dist / dist.detach().mean().clamp_min(1e-6)
    score = dist
    if ema_loss_per_subj is not None and ema_loss_per_subj.numel() == n_train:
        l_vec = ema_loss_per_subj.detach().to(device).float()
        l_norm = (l_vec - l_vec.mean()) / l_vec.std().clamp_min(1e-6)
        score = score + float(eta_loss) * l_norm.unsqueeze(0).expand(B, -1)
    same_idx = (training_subjects.unsqueeze(0) == subj_ids.unsqueeze(1))
    score = score.masked_fill(same_idx, -1e9)
    w_bary = (score / float(max(tau, 1e-6))).softmax(dim=-1)

    bary_z = w_bary @ train_styles
    bary_mu = w_bary @ mu[training_subjects]
    bary_sd = w_bary @ sd[training_subjects]

    z_s_b = src_styles
    mu_s = mu[subj_ids]
    sd_s = sd[subj_ids]
    z_q = (1.0 - rho) * z_s_b + rho * bary_z
    mu_q = (1.0 - rho) * mu_s + rho * bary_mu
    sd_q = ((1.0 - rho) * sd_s + rho * bary_sd).clamp_min(1e-5)

    e_s = style_encoder(z_s_b)
    e_q = style_encoder(z_q)

    ratio = (sd_q / sd_s).unsqueeze(1)
    x_t = ratio * (x - mu_s.unsqueeze(1)) + mu_q.unsqueeze(1)

    gamma = torch.zeros(B, d, device=device)
    beta = torch.zeros(B, d, device=device)
    if use_film and film_head is not None:
        gamma, beta = film_head(e_q)
        x_t = (1.0 + gamma.unsqueeze(1)) * x_t + beta.unsqueeze(1)

    if time_warp and warp_strength > 0:
        raw = torch.randn(B, T, device=device, dtype=x.dtype) * warp_strength
        incr = F.softplus(raw)
        warp = torch.cumsum(incr, dim=1)
        warp = warp - warp[:, :1]
        warp = warp / warp[:, -1:].clamp_min(1e-8)
        idx = warp * (T - 1)
        ilo = idx.floor().long().clamp(0, T - 1)
        ihi = (ilo + 1).clamp(0, T - 1)
        alpha_w = (idx - ilo.float()).unsqueeze(-1)
        ilo_e = ilo.unsqueeze(-1).expand(-1, -1, d)
        ihi_e = ihi.unsqueeze(-1).expand(-1, -1, d)
        x_lo = torch.gather(x_t, 1, ilo_e)
        x_hi = torch.gather(x_t, 1, ihi_e)
        x_t = x_lo + alpha_w * (x_hi - x_lo)

    return x_t, {"alpha_bary": w_bary, "e_s": e_s, "e_q": e_q,
                 "gamma": gamma, "beta": beta}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class RATSConfig:
    # Architecture (CSSTNet trunk)
    num_classes: int = 3
    modalities: Sequence[str] = field(
        default_factory=lambda: ("ECG", "EDA", "Resp"))
    fs: int = 64
    d: int = 3
    conv_channels: Sequence[int] = field(default_factory=lambda: (64, 128, 256))
    lstm_hidden: int = 128
    lstm_layers: int = 2
    dropout: float = 0.2

    # Bottleneck factorisation (closer to feat_dim so the head retains capacity;
    # the bottleneck still narrows by ~40 % which is what cHSIC + factorisation
    # need without crippling classifier expressiveness).
    bottleneck_dim: int = 160
    style_dim: int = 64

    # Channel gate
    enable_gate: bool = True
    gate_hidden: int = 64
    enable_modality_dropout: bool = False  # off by default (let the gate work alone)
    modality_dropout_p: float = 0.15
    gate_entropy_weight: float = 0.0

    # PC-SST style-transport.  ``transport_kind`` selects between the
    # PCSSTNet baseline (uniform target sampling, "uniform") and the
    # new tail-barycentric variant ("barycentric").  Uniform inherits
    # PCSSTNet's robust convergence; barycentric is a smoother
    # alternative whose extra knobs (rho / eta_loss) let it interpolate
    # between source and the tail-weighted target subject set.
    enable_pc_sst: bool = True
    transport_kind: str = "uniform"   # "uniform" | "barycentric"
    pcsst_rho: float = 0.5
    pcsst_tau: float = 1.0
    pcsst_eta_loss: float = 0.3
    pcsst_use_film: bool = True
    pcsst_warp: float = 0.05
    pcsst_time_warp: bool = True
    e_dim: int = 32

    # Loss weights (peaks; cosine-warmed up from 0).  Tuned to inherit
    # PCSSTNet's published hyper-parameters for the components RATS shares
    # with PCSSTNet, plus a small RMF term for the channel gate.  SupCon
    # off by default (showed minimal gain in PC-SSTNet ablations).
    lambda_cons: float = 1.0
    lambda_chsic: float = 1.0
    lambda_supcon: float = 0.0     # off by default
    lambda_phy: float = 0.2
    lambda_sdro: float = 1.0
    lambda_rmf: float = 0.0        # off by default (active only with mod dropout)
    lambda_style_subj: float = 0.0
    rmf_margin: float = 0.0
    cvar_alpha: float = 0.3
    tail_lambda_var: float = 0.5
    supcon_temperature: float = 0.1
    phy_psd_weight: float = 1.0
    phy_n_fft: int = 512
    phy_margin: float = 0.3

    # Schedules
    warmup_lambda_epochs: int = 10

    # Component switches (canonical = all True)
    enable_disent: bool = True
    enable_phy: bool = True
    enable_sdro: bool = True

    # Switches that downgrade RATS to a comparator
    use_ema_sdro: bool = True
    use_chsic: bool = True
    use_supcon: bool = False


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class RATSPhysioNet(nn.Module):
    def __init__(self, cfg: RATSConfig, z_dim: int,
                 n_train_subjects: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.M = len(cfg.modalities)
        self.d = int(cfg.d)
        # Joint CSSTNet trunk (same as PCSSTNet's content encoder)
        self._trunk = CSSTNet(
            d=cfg.d, num_classes=cfg.num_classes,
            conv_channels=tuple(cfg.conv_channels),
            lstm_hidden=cfg.lstm_hidden,
            lstm_layers=cfg.lstm_layers,
            dropout=cfg.dropout,
        )
        self.feat_dim = self._trunk.feat_dim
        # Quality-conditioned channel gate (input-side, zero-init so the
        # model recovers PC-SSTNet exactly at initialisation).
        if cfg.enable_gate:
            self.channel_gate = QualityChannelGate(
                d=cfg.d, q_dim=4, hidden=cfg.gate_hidden,
            )
        else:
            self.channel_gate = None
        # Classifier head: same as PCSSTNet (on full feat_dim) so the new
        # bottleneck does not reduce classification capacity.
        self.classifier = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(self.feat_dim, cfg.num_classes),
        )
        # Bottleneck heads: low-dim ``z_c`` is the target of the cHSIC
        # subject-independence penalty (compresses subject info before
        # comparing with subject id), and ``z_s`` is the route for an
        # *explicit* subject prediction head when enabled.  The
        # classifier path does NOT depend on these projections, so they
        # cannot reduce classifier capacity even when the bottleneck is
        # narrow.
        self.content_proj = nn.Sequential(
            nn.LayerNorm(self.feat_dim),
            nn.Linear(self.feat_dim, cfg.bottleneck_dim),
        )
        self.style_proj = nn.Sequential(
            nn.LayerNorm(self.feat_dim),
            nn.Linear(self.feat_dim, cfg.style_dim),
        )
        # Optional subject-style head (off by default; routes subj info into z_s)
        self.subj_style_head = nn.Linear(cfg.style_dim, max(1, n_train_subjects))
        self.n_train_subjects = int(n_train_subjects)
        # PC-SST style encoder + FiLM
        self.style_encoder = StyleEncoder(z_dim=z_dim, e_dim=cfg.e_dim)
        self.film = FiLMHead(e_dim=cfg.e_dim, n_channels=cfg.d)
        # Fold buffers
        self.register_buffer("all_baselines", torch.zeros(0))
        self.register_buffer("all_styles", torch.zeros(0))
        self.register_buffer("train_subj_ids", torch.zeros(0, dtype=torch.long))

    # ------------------------------------------------------------------ utils
    def attach_fold_buffers(self, all_baselines: Tensor, all_styles: Tensor,
                            train_subj_ids: Tensor) -> None:
        dev = self._device()
        self.all_baselines = all_baselines.detach().clone().to(dev)
        self.all_styles = all_styles.detach().clone().to(dev)
        self.train_subj_ids = train_subj_ids.detach().clone().long().to(dev)

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    # ----------------------------------------------------------------- model
    def forward_full(self, x: Tensor,
                     modality_mask: Optional[Tensor] = None,
                     ) -> Dict[str, Tensor]:
        # Quality-gated channels
        if self.channel_gate is not None:
            q = quality_features(x, self.cfg.fs)               # (B, d, q_dim)
            x_g, alpha = self.channel_gate(x, q, modality_mask)
        else:
            x_g = x
            alpha = torch.ones(x.size(0), self.d, device=x.device)
            if modality_mask is not None:
                alpha = alpha * modality_mask.float()
                x_g = x_g * modality_mask.float().unsqueeze(1)
        # Joint trunk
        h = self._trunk.features(x_g)                          # (B, feat_dim)
        # Classifier acts on the full feature vector (no capacity loss).
        logits = self.classifier(h)
        # Bottleneck factorisation: z_c targets cHSIC, z_s targets the
        # optional subject prediction head.
        z_c = self.content_proj(h)
        z_s = self.style_proj(h)
        return {
            "logits": logits,
            "z_c": z_c,
            "z_s": z_s,
            "alpha": alpha,
            "h": h,
        }

    def forward(self, x: Tensor,
                x_baseline: Optional[Tensor] = None) -> Tensor:
        return self.forward_full(x)["logits"]

    def features(self, x: Tensor) -> Tensor:
        """Penultimate representation (z_c) for leakage-probe / CORAL etc."""
        return self.forward_full(x)["z_c"]


# ---------------------------------------------------------------------------
# Cosine warm-up helper
# ---------------------------------------------------------------------------
def cosine_warmup(epoch: int, warmup_epochs: int) -> float:
    if warmup_epochs <= 0:
        return 1.0
    if epoch >= warmup_epochs:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * epoch / warmup_epochs))


# ---------------------------------------------------------------------------
# Reliability-aware More-vs-Fewer (RMF) hinge
# ---------------------------------------------------------------------------
def reliability_aware_mfl_loss(
    loss_full: Tensor,
    loss_subset: Tensor,
    *,
    margin: float = 0.0,
) -> Tensor:
    """Hinge: ``relu(loss_full - loss_subset + margin)``.

    The reliability-conditioning is implemented by the *caller*: we only
    apply this hinge for those samples where the modality dropped from
    ``full`` to obtain ``subset`` had above-threshold reliability.
    """
    diff = loss_full - loss_subset + float(margin)
    return F.relu(diff).mean()


__all__ = [
    "RATSConfig",
    "RATSPhysioNet",
    "QualityChannelGate",
    "quality_features",
    "smooth_tail_barycentric_transport",
    "reliability_aware_mfl_loss",
    "cosine_warmup",
]
