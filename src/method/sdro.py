"""
Subject-level distributionally robust optimisation (S-DRO).

The original ``dr_csst_loss`` aggregates the worst case over the *windows*
inside a minibatch.  Because windows from one subject dominate a batch by
sheer count, that loss is in practice still a sample-level loss; it cannot
upper-bound the worst-*subject* risk that a deployed wearable system
actually cares about.

S-DRO instead aggregates the per-subject mean loss with the Donsker-Varadhan
form of the KL ball:

    L_sdro(theta; rho)  =  rho * log E_{s in S_train} [ exp(L_s(theta) / rho) ]

with  ``L_s(theta) = E_{(x, y) ~ subj_s} [ ell(theta; x, y) ]``.  In the
limit rho -> infty this collapses to the average-subject ERM, while
rho -> 0+ recovers ``max_s L_s``.  See proposition 1 in the appendix for the
worst-subject upper bound.

Two estimators of the per-subject mean loss are provided -- the user asked
for *both* so we can ablate them:

    * :class:`GroupBalancedBatchSampler` (default).  Forces every minibatch
      to contain ``K_subj`` subjects with ``M_per`` windows each, so that
      ``L_s`` is estimated by a non-degenerate sample mean every step.
    * :class:`EMASubjectLossTracker` (ablation / fallback).  Maintains an
      EMA over per-subject losses across batches.  Use this when the
      group-balanced sampler is infeasible (very small subject pools or
      missing-class subjects).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Sampler


# ---------------------------------------------------------------------------
# Subject-level DRO aggregator
# ---------------------------------------------------------------------------
def subject_level_dro(per_subj_losses: Tensor, rho: float = 5.0,
                      eps: float = 1e-8) -> Tensor:
    """Donsker-Varadhan log-mean-exp over per-subject losses.

    Parameters
    ----------
    per_subj_losses : (K,) tensor of per-subject mean losses in the batch
                      (or in the EMA tracker).
    rho             : KL radius; rho -> inf collapses to mean, rho -> 0+ to max.
    """
    if per_subj_losses.numel() == 0:
        return per_subj_losses.new_zeros(())
    if rho is None or rho <= 0:
        return per_subj_losses.max()
    z = per_subj_losses.detach().max()
    return z + torch.log(
        torch.exp((per_subj_losses - z) / rho).mean().clamp_min(eps)
    ) * rho


# ---------------------------------------------------------------------------
# Subject-level CVaR (Conditional-Value-at-Risk) aggregator
# ---------------------------------------------------------------------------
def subject_cvar(per_subj_losses: Tensor, alpha: float = 0.3,
                 min_k: int = 1) -> Tensor:
    """Mean of the top ``ceil(alpha * K)`` worst per-subject losses.

    This is a sharper, distribution-free surrogate for the worst-subject
    objective than the Donsker-Varadhan form: it directly upper-bounds the
    mean of the worst alpha-fraction of subjects (which is what we report as
    the worst-subject / q10 metric in the paper).  The operator is
    differentiable through ``topk``.

    Parameters
    ----------
    per_subj_losses : (K,) tensor of per-subject mean losses (from a batch
                      sampler or an EMA tracker).
    alpha           : worst-fraction in (0, 1].  alpha=1 collapses to mean,
                      alpha->0 to max.
    min_k           : floor on the number of subjects retained.
    """
    if per_subj_losses.numel() == 0:
        return per_subj_losses.new_zeros(())
    K = int(per_subj_losses.numel())
    k = max(int(min_k), int(math.ceil(float(alpha) * K)))
    k = min(k, K)
    topk, _ = torch.topk(per_subj_losses, k, largest=True)
    return topk.mean()


def per_subject_mean(per_sample_losses: Tensor,
                     subj_ids: Tensor) -> Tensor:
    """Aggregate per-sample losses to per-subject means.  Returns a (K,)
    tensor where K is the number of *distinct* subjects in ``subj_ids`` (in
    the order they appear).
    """
    if per_sample_losses.numel() == 0:
        return per_sample_losses.new_zeros((0,))
    uniq, inv = torch.unique(subj_ids, return_inverse=True)
    K = uniq.numel()
    sums = torch.zeros(K, dtype=per_sample_losses.dtype,
                       device=per_sample_losses.device)
    sums.scatter_add_(0, inv, per_sample_losses)
    counts = torch.zeros(K, dtype=per_sample_losses.dtype,
                         device=per_sample_losses.device)
    counts.scatter_add_(0, inv,
                         torch.ones_like(per_sample_losses))
    return sums / counts.clamp_min(1.0)


# ---------------------------------------------------------------------------
# Group-balanced batch sampler
# ---------------------------------------------------------------------------
class GroupBalancedBatchSampler(Sampler[List[int]]):
    """Yield batches of size ``K_subj * M_per`` such that every batch
    contains exactly ``K_subj`` distinct subjects with ``M_per`` random
    windows each.

    Parameters
    ----------
    subj_per_sample : (N,) integer array; subj id of every sample in the
                      dataset.  Must use the dataset's *index* space, i.e.
                      ``subj_per_sample[i]`` is the subj id of sample ``i``.
    K_subj          : number of distinct subjects per batch (default 8).
    M_per           : number of windows per subject per batch (default 8).
    n_batches       : how many batches to yield per epoch.  Defaults to
                      ``floor(N / (K_subj * M_per))``.
    seed            : RNG seed for reproducibility (advanced each epoch).
    drop_last       : ignored (always drops; we yield exactly ``n_batches``).
    """

    def __init__(self, subj_per_sample: Sequence[int], K_subj: int = 8,
                 M_per: int = 8, n_batches: Optional[int] = None,
                 seed: int = 0, drop_last: bool = True):
        # NB: torch.utils.data.Sampler.__init__ in newer torch versions does
        # not accept ``data_source``; keep this empty so we don't depend on a
        # specific torch version.
        self.subj_per_sample = np.asarray(subj_per_sample, dtype=np.int64)
        self.subj_to_indices: Dict[int, np.ndarray] = {}
        for s in np.unique(self.subj_per_sample):
            self.subj_to_indices[int(s)] = np.where(
                self.subj_per_sample == int(s))[0]
        self.K_subj = int(K_subj)
        self.M_per = int(M_per)
        self.batch_size = self.K_subj * self.M_per
        n_total = len(self.subj_per_sample)
        if n_batches is None:
            n_batches = max(1, n_total // self.batch_size)
        self.n_batches = int(n_batches)
        self.seed = int(seed)
        self.epoch = 0
        self.drop_last = bool(drop_last)
        self.subjects = list(self.subj_to_indices.keys())
        if len(self.subjects) < self.K_subj:
            # Fall back: use as many subjects as available (with replacement)
            self.K_subj = max(1, len(self.subjects))
            self.batch_size = self.K_subj * self.M_per

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        for _ in range(self.n_batches):
            chosen = rng.choice(self.subjects, size=self.K_subj, replace=False)
            batch: List[int] = []
            for s in chosen:
                pool = self.subj_to_indices[int(s)]
                if len(pool) >= self.M_per:
                    idx = rng.choice(pool, size=self.M_per, replace=False)
                else:
                    idx = rng.choice(pool, size=self.M_per, replace=True)
                batch.extend(int(i) for i in idx)
            rng.shuffle(batch)
            yield batch
        self.epoch += 1

    def __len__(self) -> int:
        return self.n_batches


# ---------------------------------------------------------------------------
# EMA per-subject loss tracker (ablation / fallback)
# ---------------------------------------------------------------------------
class EMASubjectLossTracker:
    """Maintain an EMA of the per-subject mean loss over batches.

    On each ``update(per_sample_losses, subj_ids)`` call the tracker computes
    the *batch* per-subject means (no-grad) and updates the running EMA via

        ema_loss[s] = decay * ema_loss[s] + (1 - decay) * batch_mean_s

    The EMA is used only as a *selector / reweighter* for the per-batch
    differentiable loss; gradient flow itself is preserved through the
    sample-level cross-entropy (see :func:`cvar_loss_with_ema` and
    :func:`dro_loss_with_ema`).
    """

    def __init__(self, train_subj_ids: Sequence[int], decay: float = 0.9,
                 init: float = 1.0):
        self.train_subj_ids = list(int(s) for s in train_subj_ids)
        self.decay = float(decay)
        self.ema: Dict[int, float] = {s: float(init) for s in self.train_subj_ids}

    @torch.no_grad()
    def update_only(self, per_sample_losses: Tensor,
                    subj_ids: Tensor) -> Tensor:
        """Update the EMA from a batch and return the *new* EMA vector aligned
        with ``self.train_subj_ids``.  No gradient flows through the result.
        """
        if per_sample_losses.numel() == 0:
            return torch.tensor([self.ema[s] for s in self.train_subj_ids],
                                dtype=per_sample_losses.dtype,
                                device=per_sample_losses.device)
        sids = subj_ids.detach().cpu().numpy()
        losses = per_sample_losses.detach().float().cpu().numpy()
        sums: Dict[int, float] = defaultdict(float)
        counts: Dict[int, int] = defaultdict(int)
        for s, l in zip(sids, losses):
            sums[int(s)] += float(l)
            counts[int(s)] += 1
        for s, n in counts.items():
            if s not in self.ema:
                self.ema[s] = sums[s] / n
            else:
                batch_mean = sums[s] / n
                self.ema[s] = (
                    self.decay * self.ema[s] + (1 - self.decay) * batch_mean
                )
        out = torch.tensor([self.ema[s] for s in self.train_subj_ids],
                            dtype=per_sample_losses.dtype,
                            device=per_sample_losses.device)
        return out

    # Backwards-compat alias
    def update(self, per_sample_losses: Tensor, subj_ids: Tensor) -> Tensor:
        return self.update_only(per_sample_losses, subj_ids)

    def vector(self) -> Tensor:
        return torch.tensor([self.ema[s] for s in self.train_subj_ids],
                            dtype=torch.float32)


# ---------------------------------------------------------------------------
# Differentiable subject-level losses that *use* the EMA tracker for
# selection/weighting but compute the actual loss on the per-batch
# per-sample tensor (so gradients flow through the model).
# ---------------------------------------------------------------------------
def cvar_loss_with_ema(per_sample_losses: Tensor, subj_ids: Tensor,
                        tracker: "EMASubjectLossTracker",
                        alpha: float = 0.3, min_k: int = 1) -> Tensor:
    """Differentiable Subject-CVaR using an EMA-tracked tail.

    Step 1. Update the EMA tracker with the *detached* per-sample losses
            so the bookkeeping never affects the gradient.
    Step 2. Pick the top ``ceil(alpha * K_train)`` worst training subjects
            from the EMA vector (no gradient).
    Step 3. Return the mean of the *per-sample losses in the current batch*
            whose subject id is in the worst-alpha set.  The gradient
            flows through these per-sample losses, so optimisation
            actually moves the model toward better tail behaviour.
    """
    ema_vec = tracker.update_only(per_sample_losses.detach(), subj_ids)
    K = int(ema_vec.numel())
    if K == 0:
        return per_sample_losses.new_zeros(())
    k = max(int(min_k), int(math.ceil(float(alpha) * K)))
    k = min(k, K)
    worst_idx = torch.topk(ema_vec, k, largest=True).indices.tolist()
    worst_subj = [int(tracker.train_subj_ids[int(i)]) for i in worst_idx]
    worst_t = torch.as_tensor(worst_subj, dtype=subj_ids.dtype,
                               device=subj_ids.device)
    mask = (subj_ids.unsqueeze(1) == worst_t.unsqueeze(0)).any(dim=1)
    if not mask.any():
        return per_sample_losses.new_zeros(())
    return per_sample_losses[mask].mean()


def tail_aware_subject_loss(
    per_sample_losses: Tensor,
    subj_ids: Tensor,
    tracker: "EMASubjectLossTracker",
    alpha: float = 0.3,
    lambda_var: float = 0.5,
    min_k: int = 1,
) -> Tensor:
    """Subject-CVaR augmented with an explicit per-subject variance term.

    A pure CVaR loss only penalises the *top-:math:`\\alpha`* worst
    subjects.  When several subjects sit just outside that quantile the
    optimiser sees no pressure to flatten the per-subject distribution,
    which is exactly what the standard-deviation column SD\u03c3 in the
    main table picks up.

    We therefore use

        \u2113 = CVaR\u03b1 + \u03bb\u1d65 \u00b7 Var\u209b(\u00ab L\u209b \u00bb)

    where the variance is computed across *current-batch* per-subject
    means and is therefore differentiable in the same way as CVaR.  The
    EMA tracker is still updated on every call so the tail selection
    in CVaR is stable.
    """
    cvar_term = cvar_loss_with_ema(
        per_sample_losses, subj_ids, tracker,
        alpha=alpha, min_k=min_k,
    )
    if lambda_var <= 0:
        return cvar_term
    per_subj_batch = per_subject_mean(per_sample_losses, subj_ids)
    if per_subj_batch.numel() < 2:
        return cvar_term
    var_term = per_subj_batch.var(unbiased=False)
    return cvar_term + float(lambda_var) * var_term


def dro_loss_with_ema(per_sample_losses: Tensor, subj_ids: Tensor,
                       tracker: "EMASubjectLossTracker",
                       rho: float = 1.0,
                       eps: float = 1e-8) -> Tensor:
    """Differentiable log-mean-exp DRO using EMA-tracked per-subject losses.

    The EMA vector defines a softmax distribution over subjects with
    temperature ``rho``; that distribution is converted to per-sample
    weights and applied to the *current-batch* per-sample losses.  This
    keeps the gradient flowing through the per-sample tensor while still
    targeting the worst subjects in the EMA-smoothed sense.
    """
    ema_vec = tracker.update_only(per_sample_losses.detach(), subj_ids)
    if ema_vec.numel() == 0:
        return per_sample_losses.new_zeros(())
    rho_eff = float(max(rho, eps))
    z = ema_vec.detach().max()
    log_w = (ema_vec - z) / rho_eff
    w_subj = torch.softmax(log_w, dim=0)  # (K_train,)
    sub_to_w = {int(tracker.train_subj_ids[i]): float(w_subj[i].item())
                for i in range(int(w_subj.numel()))}
    w_sample = torch.as_tensor(
        [sub_to_w.get(int(s.item()), 0.0) for s in subj_ids.detach().cpu()],
        dtype=per_sample_losses.dtype, device=per_sample_losses.device,
    )
    K = float(w_subj.numel())
    return (K * w_sample * per_sample_losses).mean()
