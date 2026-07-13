"""
Content / style disentanglement for PC-SSTNet.

The content encoder ``E_c`` should produce a representation ``h_c = E_c(x)``
that:

    (a) is *predictive* of the affect label  -- handled by the classifier
        head :math:`L_\\text{cls}`;
    (b) is *invariant* to subject identity   -- handled here via a subject
        discriminator ``D`` and a Gradient Reversal Layer (GRL);
    (c) is *invariant* to PC-SST transport   -- handled here via a
        consistency loss :math:`L_\\text{cons}`.

Together (b) and (c) push ``h_c`` to encode "affect content" while ``e_s``
encodes "physiological style".  This is the central mechanism that
distinguishes PC-SSTNet from a plain CSST-Net; it should also be reflected in
the leakage-probe analysis (subject-ID accuracy on frozen ``h_c``).
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Gradient Reversal Layer
# ---------------------------------------------------------------------------
class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, lambd: float) -> Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: Tensor, lambd: float = 1.0) -> Tensor:
    """Functional GRL.  Forward is identity; backward multiplies the
    upstream gradient by ``-lambd``."""
    return _GradReverseFn.apply(x, lambd)


class GradientReversalLayer(nn.Module):
    """Module wrapper around ``grad_reverse`` with a mutable ``lambd`` so the
    trainer can cosine-anneal the adversarial strength."""

    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = float(lambd)

    def set_lambd(self, lambd: float) -> None:
        self.lambd = float(lambd)

    def forward(self, x: Tensor) -> Tensor:
        return grad_reverse(x, self.lambd)


# ---------------------------------------------------------------------------
# Subject discriminator D : h_c -> P(s)  over training subjects
# ---------------------------------------------------------------------------
class SubjectDiscriminator(nn.Module):
    """Two-layer MLP from the content embedding to a softmax over the *train
    subjects* (so its output dim equals the train-fold subject count, not the
    full subject pool).
    """

    def __init__(self, h_dim: int, n_train_subjects: int,
                 hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.n_train_subjects = int(n_train_subjects)
        self.net = nn.Sequential(
            nn.Linear(h_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_train_subjects),
        )

    def forward(self, h: Tensor) -> Tensor:
        return self.net(h)


def adversarial_subject_loss(
    discriminator: SubjectDiscriminator,
    h_c: Tensor,
    subj_ids: Tensor,
    train_subj_ids: Tensor,
    lambd: float = 1.0,
) -> Tensor:
    """Compute the GRL-adversarial subject loss.

    The discriminator sees ``h_c`` *after* the GRL: minimising its CE while
    the gradient flips through GRL forces ``E_c`` to make ``h_c`` *not*
    subject-distinguishable.  ``subj_ids`` are *global* (cache-space) ids;
    we map them into the train-subject index space so the discriminator's
    output dim matches.
    """
    n_train = int(train_subj_ids.numel())
    if n_train < 2:
        return h_c.new_zeros(())
    table = torch.full((int(train_subj_ids.max().item()) + 1,), -1,
                       dtype=torch.long, device=subj_ids.device)
    table[train_subj_ids.to(subj_ids.device)] = torch.arange(
        n_train, device=subj_ids.device)
    local = table[subj_ids]
    valid = local >= 0
    if not valid.any():
        return h_c.new_zeros(())

    h_rev = grad_reverse(h_c, lambd)
    logits = discriminator(h_rev)
    return F.cross_entropy(logits[valid], local[valid])


# ---------------------------------------------------------------------------
# HSIC-based content / subject independence penalty
# ---------------------------------------------------------------------------
def _gaussian_kernel(x: Tensor, sigma: Optional[float] = None,
                     eps: float = 1e-6) -> Tensor:
    """Gaussian RBF kernel matrix with the median heuristic for the
    bandwidth (computed without gradient).
    """
    n = x.shape[0]
    if n < 2:
        return torch.ones(n, n, device=x.device, dtype=x.dtype)
    sq_dists = torch.cdist(x, x, p=2.0).pow(2)
    if sigma is None:
        with torch.no_grad():
            med = sq_dists.detach().flatten()
            med = med[med > 0]
            sigma_sq = (med.median().clamp_min(eps).item()
                        if med.numel() > 0 else 1.0)
    else:
        sigma_sq = float(sigma) ** 2
    return torch.exp(-sq_dists / (2.0 * sigma_sq + eps))


def hsic_biased(K_x: Tensor, K_y: Tensor, eps: float = 1e-8) -> Tensor:
    """Biased HSIC estimator with explicit centring matrix:
    HSIC = (1 / (n - 1)^2) * tr(K_x H K_y H), H = I - 11^T / n.
    """
    n = K_x.shape[0]
    if n < 4:
        return K_x.new_zeros(())
    H = torch.eye(n, device=K_x.device, dtype=K_x.dtype) - 1.0 / n
    Kxh = K_x @ H
    Kyh = K_y @ H
    val = (Kxh * Kyh.t()).sum() / ((n - 1) ** 2 + eps)
    return val.clamp_min(0.0)


def hsic_subject_loss(h_c: Tensor, subj_local: Tensor,
                      n_train: int) -> Tensor:
    """HSIC(h_c, one_hot(subj)) -- a kernel-based independence penalty.

    Compared with the GRL + CE adversarial:
        * stable single-loss optimisation (no min-max instability),
        * no separate discriminator to tune,
        * directly upper bounds the mutual information between the
          content embedding and the subject identity.

    The Gaussian kernel uses the median heuristic for ``h_c``; for the
    one-hot subject indicator a linear kernel reduces to the identity
    matrix on subjects, which is perfectly fine.

    .. note::
        For the canonical PC-SSTNet we use the class-conditional variant
        :func:`class_conditional_hsic_loss`, which preserves
        label-discriminative physiological signal.  This unconditional
        version is retained as the legacy regulariser for the
        ``no_chsic`` ablation.
    """
    n = h_c.shape[0]
    if n < 4 or n_train < 2:
        return h_c.new_zeros(())
    valid = subj_local >= 0
    if valid.sum().item() < 4:
        return h_c.new_zeros(())
    h_v = h_c[valid]
    s_v = subj_local[valid]
    one_hot = F.one_hot(s_v, num_classes=int(n_train)).to(h_v.dtype)
    K_x = _gaussian_kernel(h_v)
    K_y = one_hot @ one_hot.t()
    return hsic_biased(K_x, K_y)


# ---------------------------------------------------------------------------
# Class-conditional HSIC: strip subject info *within each affect class*
# ---------------------------------------------------------------------------
def class_conditional_hsic_loss(
    h_c: Tensor,
    subj_local: Tensor,
    y: Tensor,
    n_train: int,
    n_classes: int,
    min_per_class: int = 4,
) -> Tensor:
    """Class-conditional HSIC: ``E_{y} HSIC(h_c | y, subj | y)``.

    Plain HSIC pushes :math:`h_c` away from the subject indicator
    *unconditionally*, which can also discard label-discriminative
    physiological signal (e.g. amusement increases respiratory rate;
    that increase is partly subject-specific).  The conditional form
    only penalises subject information *given the label*: within the
    "stress" cluster, samples should be subject-agnostic; within the
    "amusement" cluster, samples should be subject-agnostic; etc.  The
    label-discriminative direction in :math:`h_c` is left untouched.

    Implemented as the per-class average of biased HSIC.
    """
    if h_c.shape[0] < min_per_class * 2 or n_train < 2:
        return h_c.new_zeros(())
    total = h_c.new_zeros(())
    counted = 0
    for cls in range(int(n_classes)):
        cls_mask = (y == cls) & (subj_local >= 0)
        if int(cls_mask.sum().item()) < min_per_class:
            continue
        h_v = h_c[cls_mask]
        s_v = subj_local[cls_mask]
        if int(torch.unique(s_v).numel()) < 2:
            continue
        one_hot = F.one_hot(s_v, num_classes=int(n_train)).to(h_v.dtype)
        K_x = _gaussian_kernel(h_v)
        K_y = one_hot @ one_hot.t()
        total = total + hsic_biased(K_x, K_y)
        counted += 1
    if counted == 0:
        return h_c.new_zeros(())
    return total / float(counted)


# ---------------------------------------------------------------------------
# Cross-subject supervised contrastive loss
# ---------------------------------------------------------------------------
def cross_subject_supcon_loss(
    h_clean: Tensor,
    h_trans: Tensor,
    y: Tensor,
    subj_ids: Tensor,
    temperature: float = 0.1,
    require_diff_subject: bool = True,
) -> Tensor:
    """Supervised contrastive loss with cross-subject positive bias.

    For every anchor (a clean view), positives are samples sharing the
    same label, with a strict preference for *different* subjects (to
    realise the "same emotion, different physiology" pull) and for the
    *style-transported* counterpart (which by construction has the same
    label and a different subject style).  Negatives are samples with a
    different label.

    Implementation
    --------------
    * Build a bank of size ``2B`` by stacking clean and transported
      views; both copies inherit the original label and subject.
    * Anchor-positive similarity uses cosine similarity scaled by
      ``1/temperature``.
    * The transported counterpart of the same window always counts as
      a positive (same label, distinct style).  Other same-label
      samples count as positives too; if ``require_diff_subject`` is
      true we exclude same-label same-subject pairs from the positive
      set so the contrastive pressure is always cross-subject.
    """
    if h_clean.shape[0] < 2:
        return h_clean.new_zeros(())
    h_all = torch.cat([h_clean, h_trans], dim=0)
    h_n = F.normalize(h_all, dim=-1)
    sim = h_n @ h_n.t() / float(max(temperature, 1e-6))

    n2 = h_all.size(0)
    diag = torch.eye(n2, dtype=torch.bool, device=h_all.device)
    sim = sim.masked_fill(diag, -1e9)

    y_all = torch.cat([y, y], dim=0)
    s_all = torch.cat([subj_ids, subj_ids], dim=0)

    same_label = y_all.unsqueeze(0) == y_all.unsqueeze(1)
    pos_mask = same_label & ~diag
    if require_diff_subject:
        diff_subject = s_all.unsqueeze(0) != s_all.unsqueeze(1)
        # Always keep the (anchor, transported counterpart) pair as a positive
        B = h_clean.size(0)
        idx = torch.arange(B, device=h_all.device)
        keep_pair = torch.zeros(n2, n2, dtype=torch.bool, device=h_all.device)
        keep_pair[idx, idx + B] = True
        keep_pair[idx + B, idx] = True
        pos_mask = pos_mask & (diff_subject | keep_pair)

    has_pos = pos_mask.any(dim=-1)
    if not has_pos.any():
        return h_clean.new_zeros(())

    log_denom = torch.logsumexp(sim, dim=-1, keepdim=True)
    log_prob = sim - log_denom
    pos_count = pos_mask.float().sum(dim=-1).clamp_min(1.0)
    mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=-1) / pos_count
    return -(mean_log_prob_pos[has_pos].mean())


# ---------------------------------------------------------------------------
# Consistency loss between two PC-SST views
# ---------------------------------------------------------------------------
def consistency_loss(h_a: Tensor, h_b: Tensor,
                     mode: str = "l2_norm") -> Tensor:
    """Penalise content drift between two style-transported views of the
    same source window.  ``h_*`` are pre-classifier penultimate features.

    Modes
    -----
    ``"l2"``      : ``E[||h_a - h_b||^2]``
    ``"l2_norm"`` : same on L2-normalised features (cosine-style; default)
    ``"cos"``     : ``E[1 - cos(h_a, h_b)]``
    """
    if mode == "l2":
        return (h_a - h_b).pow(2).sum(dim=-1).mean()
    if mode == "l2_norm":
        a = F.normalize(h_a, p=2, dim=-1)
        b = F.normalize(h_b, p=2, dim=-1)
        return (a - b).pow(2).sum(dim=-1).mean()
    if mode == "cos":
        sim = F.cosine_similarity(h_a, h_b, dim=-1)
        return (1.0 - sim).mean()
    raise ValueError(f"unknown consistency mode: {mode}")


# ---------------------------------------------------------------------------
# Subject-id mapping helper
# ---------------------------------------------------------------------------
def map_global_to_local(subj_ids: Tensor,
                        train_subj_ids: Tensor) -> Tensor:
    """Convert ``subj_ids`` (global cache-space ids) to a contiguous local
    index in ``[0, n_train)`` based on ``train_subj_ids``.  Returns ``-1``
    for any subj outside the training pool (validation/test subjects)."""
    table = torch.full((int(train_subj_ids.max().item()) + 1,), -1,
                       dtype=torch.long, device=subj_ids.device)
    table[train_subj_ids.to(subj_ids.device)] = torch.arange(
        train_subj_ids.numel(), device=subj_ids.device)
    return table[subj_ids]
