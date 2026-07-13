"""
Domain-Generalisation training steps for the strict blind LOSO trainer.

Wraps IRM / GroupDRO / CORAL into the
:func:`src.training.blind_loso.default_train_step` signature so all DG
baselines run under the same matched protocol as PC-SSTNet (the reviewer's
"identical protocol for every method" requirement).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class DGStepConfig:
    method: str = "irm"            # 'irm' | 'groupdro' | 'coral'
    irm_lambda: float = 1.0
    irm_anneal_epochs: int = 2
    dro_eta: float = 1.0
    coral_lambda: float = 1.0


def _irm_penalty(logits: Tensor, y: Tensor) -> Tensor:
    scale = torch.tensor(1.0, device=logits.device, requires_grad=True)
    l = F.cross_entropy(logits * scale, y)
    g = torch.autograd.grad(l, [scale], create_graph=True)[0]
    return g ** 2


def _coral_stat(feat: Tensor) -> Tensor:
    n = feat.shape[0]
    fc = feat - feat.mean(dim=0, keepdim=True)
    return (fc.T @ fc) / max(1, n - 1)


def _try_features(model: nn.Module, x: Tensor) -> Optional[Tensor]:
    """Best-effort penultimate feature extraction.  Falls back to None when
    the model has no ``features`` method (CORAL skips the term then)."""
    if hasattr(model, "features"):
        try:
            return model.features(x)
        except Exception:
            return None
    return None


def make_dg_step(dg_cfg: DGStepConfig):
    """Return a train_step_fn compatible with ``run_loso_blind``."""
    method = dg_cfg.method.lower()

    def step(model, batch, train_cfg, ctx) -> Tuple[Tensor, Dict[str, float]]:
        x = batch["x"]; y = batch["y"]; subj = batch["subj"]
        ep = batch.get("epoch", 1)
        loss_fn = ctx["loss_fn"]
        logits = model(x)
        erm = loss_fn(logits, y)
        parts: Dict[str, float] = {"erm": float(erm.item())}

        if method == "irm":
            anneal = 1.0 if ep > dg_cfg.irm_anneal_epochs else 0.0
            pen = logits.new_zeros(()); cnt = 0
            for s in subj.unique():
                m = subj == s
                if int(m.sum()) < 2:
                    continue
                pen = pen + _irm_penalty(logits[m], y[m])
                cnt += 1
            if cnt > 0:
                pen = pen / cnt
            lam = dg_cfg.irm_lambda * anneal
            total = erm + lam * pen
            if lam > 1.0:
                total = total / lam
            parts["irm_pen"] = float(pen.item())
            return total, parts

        if method == "groupdro":
            # Soft worst-subject loss with per-step exponentiated weights.
            # We keep a state dict on `ctx` to persist across steps.
            train_subj_ids = ctx["train_subj_ids"]
            state_key = "_dg_dom_q"
            n_dom = int(train_subj_ids.numel())
            if state_key not in ctx:
                ctx[state_key] = torch.ones(
                    n_dom, device=x.device) / max(1, n_dom)
            dom_q = ctx[state_key]
            subj_to_idx = {int(s.item()): i for i, s in enumerate(train_subj_ids)}
            per_losses, idxs = [], []
            for s in subj.unique():
                m = subj == s
                if int(s.item()) not in subj_to_idx:
                    continue
                if int(m.sum()) == 0:
                    continue
                per_losses.append(loss_fn(logits[m], y[m]))
                idxs.append(subj_to_idx[int(s.item())])
            if not per_losses:
                return erm, parts
            L_vec = torch.stack(per_losses)
            idx_t = torch.tensor(idxs, device=x.device, dtype=torch.long)
            with torch.no_grad():
                dom_q[idx_t] = dom_q[idx_t] * torch.exp(
                    dg_cfg.dro_eta * L_vec.detach())
                dom_q = dom_q / dom_q.sum().clamp_min(1e-8)
                ctx[state_key] = dom_q
            total = (dom_q[idx_t] * L_vec).sum() * float(n_dom)
            parts["dro"] = float(total.item())
            return total, parts

        if method == "coral":
            feat = _try_features(model, x)
            if feat is None:
                return erm, parts
            covs = []
            for s in subj.unique():
                m = subj == s
                if int(m.sum()) < 2:
                    continue
                covs.append(_coral_stat(feat[m]))
            if len(covs) < 2:
                return erm, parts
            pen = x.new_zeros(())
            cnt = 0
            for i in range(len(covs)):
                for j in range(i + 1, len(covs)):
                    pen = pen + (covs[i] - covs[j]).pow(2).sum()
                    cnt += 1
            pen = pen / max(1, cnt)
            total = erm + dg_cfg.coral_lambda * pen
            parts["coral_pen"] = float(pen.item())
            return total, parts

        # Unknown method: fall back to ERM
        return erm, parts

    return step
