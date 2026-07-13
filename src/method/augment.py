"""
CSST (Cross-Subject Statistics Transfer) and SIR (Subject-Invariance
Regularizer) -- the paper's two algorithmic innovations.

Motivation
----------
Cross-subject (LOSO) generalization is limited by the Lie group symmetry
G = R^d x R_+^d (per-channel baseline shift and reactivity scale) that acts
on physiological signals: two subjects at the same affect state differ
primarily by g in G.  Standard training entangles g with the label; we
explicitly transport each window onto another training subject's statistics
during augmentation.

Let (mu_s, sigma_s) denote subject s's baseline mean and per-channel std.
CSST transports a window x of subject i to the statistics of another
training subject j via

        T_{i->j}(x) = (sigma_j / sigma_i) * (x - mu_i) + mu_j                (1)

By Proposition 1 (paper main text) T_{i->j} preserves the affect label since
it is a G-action.  Unlike Gaussian gauge augmentation (SGA), CSST samples g
from the *empirical* subject-pair distribution, which is an unbiased
estimator of the LOSO-test marginal (Theorem 4).

DR-CSST
-------
Replace the uniform aggregation over per-sample CSST losses with the
Donsker-Varadhan dual of the KL-constrained worst case:

        L_DR(theta; rho) = rho * log E_j [ exp(l_j(theta) / rho) ]

which reduces to ERM as rho -> infty and to max-loss as rho -> 0+.

SIR (Subject-Invariance Regularizer)
------------------------------------
For each sample, we additionally draw a *second* random transport x_t' and
penalize the logit disparity

        L_SIR = E [ || f(x_t) - f(x_t') ||^2 ]                                (2)

which upper-bounds the Theorem-1 gauge violation and therefore the LOSO
generalization gap.  SIR is complementary to CSST: CSST shifts the training
distribution; SIR regularizes the function.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def _baseline_stats(baselines: Tensor, eps: float = 1e-5) -> Tuple[Tensor, Tensor]:
    """Per-subject baseline mean and per-channel std.

    baselines: (n_subj, T_b, d).  Returns (mu, sd) each of shape (n_subj, d).
    """
    mu = baselines.mean(dim=1)
    sd = baselines.std(dim=1).clamp_min(eps)
    return mu, sd


def csst_transport(
    x: Tensor,
    subj_ids: Tensor,
    all_baselines: Tensor,
    training_subjects: Tensor,
    *,
    warp_strength: float = 0.05,
    time_warp: bool = True,
) -> Tensor:
    """Apply Cross-Subject Statistics Transfer to a batch.

    Parameters
    ----------
    x                 : (B, T, d) training windows
    subj_ids          : (B,) integer source subject ids in [0, n_subj)
    all_baselines     : (n_subj, T_b, d) baseline windows for ALL subjects
    training_subjects : (n_train,) subject ids allowed as transport targets
    warp_strength     : std of additional random monotone time warp (0 disables)
    time_warp         : compose with a small random time-warp

    Returns
    -------
    x_t : (B, T, d) transported windows.  Labels are unchanged (Proposition 1).
    """
    B, T, d = x.shape
    device = x.device
    n_train = int(training_subjects.numel())
    if n_train < 2:
        return x.clone()

    mu, sd = _baseline_stats(all_baselines)

    j_idx = torch.randint(0, n_train, (B,), device=device)
    j_subj = training_subjects[j_idx]
    collision = j_subj == subj_ids
    if collision.any():
        j_idx = torch.where(collision, (j_idx + 1) % n_train, j_idx)
        j_subj = training_subjects[j_idx]

    mu_i = mu[subj_ids]
    sd_i = sd[subj_ids]
    mu_j = mu[j_subj]
    sd_j = sd[j_subj]

    ratio = (sd_j / sd_i).unsqueeze(1)
    x_t = ratio * (x - mu_i.unsqueeze(1)) + mu_j.unsqueeze(1)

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

    return x_t


def dr_csst_loss(per_sample_losses: Tensor, rho: float = 5.0,
                 eps: float = 1e-8) -> Tensor:
    """Distributionally Robust CSST aggregator (KL-ball worst case).

        L_DR = rho * log( (1/B) sum_i exp(l_i / rho) )

    rho -> inf  =>  mean (ERM);  rho -> 0+  =>  max.
    """
    if per_sample_losses.numel() == 0:
        return per_sample_losses.new_zeros(())
    l = per_sample_losses
    if rho is None or rho <= 0:
        return l.max()
    z = l.detach().max()
    lse = z + torch.log(torch.exp((l - z) / rho).mean().clamp_min(eps)) * rho
    return lse


def sir_loss(
    model,
    x: Tensor,
    subj_ids: Tensor,
    all_baselines: Tensor,
    training_subjects: Tensor,
    *,
    warp_strength: float = 0.05,
) -> Tensor:
    """Subject-Invariance Regularizer.

    Draw two independent CSST transports of x and penalize the L2 difference
    of the resulting logits.  This directly upper-bounds the gauge violation.
    """
    x_a = csst_transport(x, subj_ids, all_baselines, training_subjects,
                         warp_strength=warp_strength, time_warp=True)
    x_b = csst_transport(x, subj_ids, all_baselines, training_subjects,
                         warp_strength=warp_strength, time_warp=True)
    logits_a = model(x_a)
    logits_b = model(x_b)
    return (logits_a - logits_b).pow(2).mean()


@torch.no_grad()
def monte_carlo_gauge_violation(
    model,
    x: Tensor,
    subj_ids: Tensor,
    all_baselines: Tensor,
    training_subjects: Tensor,
    *,
    n_gauges: int = 16,
    warp_strength: float = 0.05,
) -> float:
    """Evaluation-time Monte-Carlo estimate of mean L2 logit change under
    random CSST transports (empirical subject-pair prior).  Lower is better;
    zero corresponds to exact LOSO gauge invariance.
    """
    anchor = model(x)
    total = x.new_zeros((), dtype=torch.float64)
    for _ in range(n_gauges):
        x_t = csst_transport(x, subj_ids, all_baselines, training_subjects,
                             warp_strength=warp_strength, time_warp=True)
        diff = model(x_t) - anchor
        total = total + torch.norm(diff, p=2, dim=1).mean().double()
    return float((total / max(1, n_gauges)).item())
