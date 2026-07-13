"""
Physiology-Constrained Subject Style Transport (PC-SST).

This module replaces the mean/std-only ``csst_transport`` in
:mod:`src.method.augment` with a richer, *learnable* transport that

    (i)  uses the full physiological style vector ``z_s`` (HRV, EDA tonic /
         phasic, respiration rate, PSD bands, quantiles) instead of the bare
         channel mean/std as a description of subject style;
    (ii) feeds ``z_s`` through a small ``StyleEncoder`` to obtain an
         embedding ``e_s`` that *can be regularised* (consistency, leakage,
         physiological preservation losses act on ``e_s``);
    (iii) applies an AdaIN-style affine residual on top of the analytical
         (sd_q / sd_s) * (x - mu_s) + mu_q whitening so that the transport
         can also model nonlinear style differences.

The original mean/std-only ``csst_transport`` is **kept** in
``src/method/augment.py`` and used as the **CSST-Net** comparator baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Style encoder g : z_s -> e_s
# ---------------------------------------------------------------------------
class StyleEncoder(nn.Module):
    """Tiny MLP from ``z_s`` (raw physiological style features, dim ~50) to
    ``e_s`` (embedding, default dim 32).

    The output is L2-normalised so that downstream FiLM heads see a bounded
    representation regardless of the input scale.
    """

    def __init__(self, z_dim: int, e_dim: int = 32, hidden: int = 64,
                 dropout: float = 0.1, l2_normalize: bool = True):
        super().__init__()
        self.z_dim = z_dim
        self.e_dim = e_dim
        self.l2_normalize = l2_normalize
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, e_dim),
        )

    def forward(self, z: Tensor) -> Tensor:
        e = self.net(z)
        if self.l2_normalize:
            e = F.normalize(e, p=2, dim=-1)
        return e


# ---------------------------------------------------------------------------
# FiLM head: e_q -> per-channel (gamma, beta) residual scale/offset
# ---------------------------------------------------------------------------
class FiLMHead(nn.Module):
    """Maps target style embedding ``e_q`` to per-channel residual
    (gamma, beta) ∈ R^{2d}.  We apply ``tanh`` and a strong scale clamp so
    the residual is a *small correction* on top of the analytical AdaIN
    transport (this is critical for L_phy preservation).
    """

    def __init__(self, e_dim: int, n_channels: int, max_gamma: float = 0.3,
                 max_beta: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(e_dim, 2 * n_channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.max_gamma = max_gamma
        self.max_beta = max_beta

    def forward(self, e: Tensor) -> Tuple[Tensor, Tensor]:
        gb = self.proj(e)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = torch.tanh(gamma) * self.max_gamma
        beta = torch.tanh(beta) * self.max_beta
        return gamma, beta


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------
def _baseline_stats(baselines: Tensor, eps: float = 1e-5) -> Tuple[Tensor, Tensor]:
    """Per-subject baseline mean / std.  baselines: (n_subj, T_b, d)."""
    mu = baselines.mean(dim=1)
    sd = baselines.std(dim=1).clamp_min(eps)
    return mu, sd


@dataclass
class PCSSTBatchInfo:
    """Companion struct returned alongside the transported batch.  Used by
    the consistency / phy losses and the analysis modules.
    """
    target_subj: Tensor    # (B,) target subject id (in [0, n_subj))
    e_s: Tensor            # (B, e_dim) source style embedding
    e_q: Tensor            # (B, e_dim) target style embedding
    gamma: Tensor          # (B, d)
    beta: Tensor           # (B, d)


def _hard_target_sample(
    subj_ids: Tensor,
    training_subjects: Tensor,
    all_styles: Tensor,
    *,
    ema_loss_per_subj: Optional[Tensor] = None,
    eta_dist: float = 1.5,
    beta_loss: float = 1.0,
    temperature: float = 1.0,
    avoid_self: bool = True,
) -> Tensor:
    """Sample a target training subject for every source.

    Probability of picking train subject :math:`j` for source :math:`s`
    is proportional to

        exp\u207b\u00b9(eta_dist \u00b7 d(z\u209b, z\u2c7c) + beta_loss \u00b7 \u00abEMA loss_j\u00bb)

    so that the model is preferentially trained on far-away physiological
    styles whose EMA training loss is currently high.  This realises
    "hard style transport" instead of uniform target sampling.
    """
    n_train = int(training_subjects.numel())
    device = subj_ids.device
    train_styles = all_styles[training_subjects]                          # (K, Z)
    src_styles = all_styles[subj_ids]                                     # (B, Z)
    # Pairwise L2 distance (B, K) on z-space styles
    dist = torch.cdist(src_styles.float(), train_styles.float(), p=2.0)
    # Normalise distances so eta_dist is a unit-free temperature
    if dist.numel() > 0:
        scale = dist.detach().mean().clamp_min(1e-6)
        dist = dist / scale

    logits = float(eta_dist) * dist
    if ema_loss_per_subj is not None and ema_loss_per_subj.numel() == n_train:
        loss_vec = ema_loss_per_subj.detach().to(device).float()
        loss_norm = (loss_vec - loss_vec.mean()) / loss_vec.std().clamp_min(1e-6)
        logits = logits + float(beta_loss) * loss_norm.unsqueeze(0).expand(
            subj_ids.size(0), -1)
    if temperature != 1.0:
        logits = logits / float(max(temperature, 1e-6))
    if avoid_self:
        same_idx = (training_subjects.unsqueeze(0) ==
                    subj_ids.unsqueeze(1))                                # (B, K)
        logits = logits.masked_fill(same_idx, -1e9)

    # Categorical sample through Gumbel-max (same distribution as
    # ``torch.multinomial`` but uses standard ``rand`` + ``argmax`` so
    # the implementation is fully cuDNN-deterministic across seeds.
    gumbel = -torch.log(-torch.log(
        torch.rand_like(logits, dtype=torch.float32).clamp_min(1e-9)
    ).clamp_min(1e-9))
    j_idx = torch.argmax(logits + gumbel, dim=-1)
    j_subj = training_subjects[j_idx]
    return j_subj


def pc_sst_transport(
    x: Tensor,
    subj_ids: Tensor,
    all_baselines: Tensor,
    all_styles: Tensor,
    training_subjects: Tensor,
    style_encoder: StyleEncoder,
    film_head: Optional[FiLMHead] = None,
    *,
    warp_strength: float = 0.05,
    time_warp: bool = True,
    use_film: bool = True,
    target_subj_override: Optional[Tensor] = None,
    hard_sampling: bool = False,
    ema_loss_per_subj: Optional[Tensor] = None,
    hard_eta_dist: float = 1.5,
    hard_beta_loss: float = 1.0,
) -> Tuple[Tensor, PCSSTBatchInfo]:
    """Apply Physiology-Constrained Subject Style Transport to a batch.

    Parameters
    ----------
    x                 : (B, T, d) source windows
    subj_ids          : (B,) source subject ids
    all_baselines     : (n_subj, T_b, d) baselines for ALL subjects
    all_styles        : (n_subj, Z) physiological style vectors (already
                        train-fold-fit + z-score-normalised)
    training_subjects : (n_train,) subject ids allowed as transport targets
    style_encoder     : the StyleEncoder module
    film_head         : optional FiLMHead (skipped if None or use_film=False)
    warp_strength     : std of additional random monotone time warp
    time_warp         : compose with a small random time warp
    use_film          : disable FiLM residual to recover pure analytical PC-SST
    target_subj_override : optional precomputed target subject ids (B,)

    Returns
    -------
    (x_tilde, info)  -- info contains target subj, e_s, e_q, gamma, beta
                        for downstream regularisers.
    """
    B, T, d = x.shape
    device = x.device
    n_train = int(training_subjects.numel())
    if n_train < 2:
        empty = torch.zeros(B, 1, device=device)
        return x.clone(), PCSSTBatchInfo(
            target_subj=subj_ids.clone(), e_s=empty, e_q=empty,
            gamma=torch.zeros(B, d, device=device),
            beta=torch.zeros(B, d, device=device),
        )

    mu, sd = _baseline_stats(all_baselines)

    if target_subj_override is not None:
        j_subj = target_subj_override.to(device).long()
    elif hard_sampling:
        j_subj = _hard_target_sample(
            subj_ids, training_subjects, all_styles,
            ema_loss_per_subj=ema_loss_per_subj,
            eta_dist=hard_eta_dist, beta_loss=hard_beta_loss,
            avoid_self=True,
        ).to(device).long()
    else:
        j_idx = torch.randint(0, n_train, (B,), device=device)
        j_subj = training_subjects[j_idx]
        collision = j_subj == subj_ids
        if collision.any():
            shifted = (j_idx + 1) % n_train
            j_subj = torch.where(collision, training_subjects[shifted], j_subj)

    mu_s = mu[subj_ids]; sd_s = sd[subj_ids]
    mu_q = mu[j_subj];   sd_q = sd[j_subj]

    z_s = all_styles[subj_ids]
    z_q = all_styles[j_subj]
    e_s = style_encoder(z_s)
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
        alpha = (idx - ilo.float()).unsqueeze(-1)
        ilo_e = ilo.unsqueeze(-1).expand(-1, -1, d)
        ihi_e = ihi.unsqueeze(-1).expand(-1, -1, d)
        x_lo = torch.gather(x_t, 1, ilo_e)
        x_hi = torch.gather(x_t, 1, ihi_e)
        x_t = x_lo + alpha * (x_hi - x_lo)

    info = PCSSTBatchInfo(target_subj=j_subj, e_s=e_s, e_q=e_q,
                          gamma=gamma, beta=beta)
    return x_t, info
