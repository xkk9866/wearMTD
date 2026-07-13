"""
Glue between :class:`src.method.pcsstnet.PCSSTNet` and the strict blind LOSO
trainer in :mod:`src.training.blind_loso`.

The trainer needs four hooks to drive PC-SSTNet correctly:

    * ``model_fn``       : build the network with the right ``z_dim`` and
                           ``n_train_subjects`` for the *current* fold.
    * ``setup_fold_fn``  : fit the train-only z-score normaliser on the
                           physiological style vectors and attach the
                           resulting tensors as buffers.
    * ``train_loader_fn``: optionally swap the default DataLoader for one
                           with a :class:`GroupBalancedBatchSampler`.
    * ``extra_ctx_fn``   : add the EMA tracker (when in EMA-mode S-DRO) and
                           the loss bookkeeping items the step function
                           expects.

All three of these are folded into :func:`make_pcsstnet_blind_runner`, which
returns the keyword-argument dict to splat into ``run_loso_blind``.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from src.datasets.wesad import WESADDataset
from src.method.pcsstnet import PCSSTNet, PCSSTNetConfig, make_pcsstnet_train_step
from src.method.sdro import EMASubjectLossTracker, GroupBalancedBatchSampler
from src.method.style import (
    apply_imputation,
    fit_style_normalizer,
    physio_style_matrix,
    physio_style_spec,
)


def precompute_styles(cache_path: str) -> Dict[str, Any]:
    """Compute the raw physiological style matrix for every subject *once*
    from the dataset cache.  This is expensive (HRV / EDA-phasic via
    NeuroKit2) so we cache it across folds.
    """
    meta = np.load(cache_path, allow_pickle=False)
    baselines = meta["baselines"].astype(np.float32)   # (S, T_b, d)
    fs = int(meta["fs"])
    modalities = list(meta["modalities"])
    spec = physio_style_spec(modalities, fs)
    z_raw = physio_style_matrix(baselines, modalities, fs)   # (S, Z)
    return {
        "baselines": torch.from_numpy(baselines).float(),
        "z_raw": z_raw.astype(np.float32),
        "spec": spec,
        "modalities": modalities,
        "fs": fs,
    }


def make_pcsstnet_blind_runner(
    cfg: PCSSTNetConfig,
    cache_path: str,
    K_subj: int = 8,
    M_per: int = 8,
    use_group_balanced: Optional[bool] = None,
    style_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the kwargs dict to pass to :func:`run_loso_blind`.

    When ``use_group_balanced`` is None the choice is inferred from the
    objective: EMA S-DRO uses the default shuffled loader, while the legacy
    non-EMA group objective uses the group-balanced sampler.
    """
    if style_cache is None:
        style_cache = precompute_styles(cache_path)
    z_raw_np = style_cache["z_raw"]            # (S, Z) float32 np
    z_dim = z_raw_np.shape[1]
    if use_group_balanced is None:
        use_group_balanced = not bool(cfg.use_ema_sdro)

    def model_fn(d, num_classes, fs, modalities, fold_info):
        n_train = int(len(fold_info["train_subj_ids"]))
        local_cfg = PCSSTNetConfig(**{**asdict(cfg),
                                      "d": d, "num_classes": num_classes,
                                      "fs": fs,
                                      "modalities": tuple(modalities)})
        return PCSSTNet(local_cfg, z_dim=z_dim, n_train_subjects=n_train)

    def setup_fold_fn(model: PCSSTNet, fold_info: Dict[str, Any]) -> None:
        train_idx = fold_info["train_subj_ids"]
        if isinstance(train_idx, Tensor):
            train_idx_np = train_idx.detach().cpu().numpy()
        else:
            train_idx_np = np.asarray(train_idx)
        normalizer = fit_style_normalizer(z_raw_np[train_idx_np])
        z_norm = apply_imputation(
            normalizer.transform(z_raw_np), normalizer)
        all_styles = torch.from_numpy(z_norm).float()
        all_baselines = fold_info["all_baselines"].float()
        train_subj_ids = train_idx if isinstance(train_idx, Tensor) else \
            torch.tensor(train_idx_np, dtype=torch.long)
        model.attach_fold_buffers(all_baselines, all_styles, train_subj_ids)

    def train_loader_fn(train_ds: WESADDataset, train_cfg, ctx_extra):
        if not use_group_balanced:
            return DataLoader(
                train_ds, batch_size=train_cfg.batch_size, shuffle=True,
                num_workers=0, pin_memory=True,
            )
        subj_per_sample = np.asarray(train_ds.subj, dtype=np.int64)
        sampler = GroupBalancedBatchSampler(
            subj_per_sample=subj_per_sample,
            K_subj=K_subj, M_per=M_per, seed=int(train_cfg.seed),
        )
        return DataLoader(
            train_ds, batch_sampler=sampler,
            num_workers=0, pin_memory=True,
        )

    def extra_ctx_fn(fold_info):
        ctx: Dict[str, Any] = {"modalities": fold_info["modalities"],
                                "fs": fold_info["fs"]}
        if cfg.use_ema_sdro:
            ctx["ema_tracker"] = EMASubjectLossTracker(
                train_subj_ids=fold_info["train_subj_list"], decay=0.9,
            )
        return ctx

    return {
        "model_fn": model_fn,
        "setup_fold_fn": setup_fold_fn,
        "train_loader_fn": train_loader_fn,
        "extra_ctx_fn": extra_ctx_fn,
        "pass_fold_info_to_model": True,
        "train_step_fn": make_pcsstnet_train_step(cfg),
    }
