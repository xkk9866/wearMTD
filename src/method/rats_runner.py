"""
Glue between ``RATSPhysioNet`` and the strict blind LOSO trainer.

Mirrors :mod:`src.method.pcsst_runner` but wires the new modality-expert
forward and the new (RMF + bottleneck-factorisation + smooth tail-barycentric
PC-SST) train step.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from src.datasets.wesad import WESADDataset
from src.method.disentangle import (
    class_conditional_hsic_loss,
    consistency_loss,
    cross_subject_supcon_loss,
    hsic_subject_loss,
    map_global_to_local,
)
from src.method.pc_sst import pc_sst_transport
from src.method.phy_loss import PhyLossConfig, phy_loss
from src.method.rats import (
    RATSConfig,
    RATSPhysioNet,
    cosine_warmup,
    reliability_aware_mfl_loss,
    smooth_tail_barycentric_transport,
)
from src.method.sdro import (
    EMASubjectLossTracker,
    GroupBalancedBatchSampler,
    cvar_loss_with_ema,
    per_subject_mean,
    subject_cvar,
    tail_aware_subject_loss,
)
from src.method.style import (
    apply_imputation,
    fit_style_normalizer,
    physio_style_matrix,
)


# ---------------------------------------------------------------------------
# Style cache (re-uses the PC-SST style featuriser)
# ---------------------------------------------------------------------------
def precompute_styles_for_rats(cache_path: str) -> Dict[str, Any]:
    meta = np.load(cache_path, allow_pickle=False)
    baselines = meta["baselines"].astype(np.float32)
    fs = int(meta["fs"])
    modalities = list(meta["modalities"])
    z_raw = physio_style_matrix(baselines, modalities, fs)
    return {
        "baselines": torch.from_numpy(baselines).float(),
        "z_raw": z_raw.astype(np.float32),
        "modalities": modalities,
        "fs": fs,
    }


# ---------------------------------------------------------------------------
# Train-step factory
# ---------------------------------------------------------------------------
def make_rats_train_step(cfg: RATSConfig):
    """Return a callable ``step(model, batch, train_cfg, ctx)`` compatible
    with :func:`src.training.blind_loso.run_loso_blind`.
    """

    def _modality_dropout_mask(B: int, M: int, p: float,
                               device: torch.device) -> Tensor:
        """Produce a (B, M) mask where each row independently drops *one*
        random modality with probability ``p``.  We only ever drop *one*
        modality (so the row is never all zero)."""
        mask = torch.ones(B, M, device=device)
        if p <= 0 or M < 2:
            return mask
        do_drop = torch.rand(B, device=device) < p
        if not do_drop.any():
            return mask
        drop_idx = torch.randint(0, M, (B,), device=device)
        rows = torch.arange(B, device=device)[do_drop]
        cols = drop_idx[do_drop]
        mask[rows, cols] = 0.0
        return mask

    def step(model: RATSPhysioNet,
             batch: Dict[str, Any],
             train_cfg,
             ctx: Dict[str, Any]) -> Tuple[Tensor, Dict[str, float]]:
        x = batch["x"]
        y = batch["y"]
        subj = batch["subj"]
        ep = batch.get("epoch", 1)
        loss_fn = ctx["loss_fn"]
        loss_fn_none = ctx["loss_fn_none"]
        warmup = cosine_warmup(ep - 1, cfg.warmup_lambda_epochs)

        # ------------------- Clean pass with full modalities ----------------
        out_full = model.forward_full(x)
        l_cls = loss_fn(out_full["logits"], y)
        total = l_cls
        parts: Dict[str, float] = {"cls": float(l_cls.item())}

        # Track gate alpha distribution (no loss; just for logging)
        if cfg.enable_gate:
            alpha = out_full["alpha"].detach()
            parts["gate_alpha_mean_last_mod"] = float(alpha[:, -1].mean().item())

        # ----------------- Modality-dropout subset pass + RMF ---------------
        if (cfg.enable_modality_dropout and model.d >= 2 and
                cfg.modality_dropout_p > 0):
            B = x.size(0)
            mask = _modality_dropout_mask(
                B, model.d, cfg.modality_dropout_p, x.device,
            )
            do_dropped = (mask.sum(-1) < model.d).any()
            if do_dropped:
                out_sub = model.forward_full(x, modality_mask=mask)
                l_sub_cls = loss_fn(out_sub["logits"], y)
                total = total + 0.3 * warmup * l_sub_cls
                parts["cls_sub"] = float(l_sub_cls.item())

                if cfg.lambda_rmf > 0:
                    # Hinge: full should not be worse than subset on the rows
                    # where the dropped modality has above-mean reliability
                    # (Reliability-aware More-vs-Fewer).
                    with torch.no_grad():
                        alpha_full = out_full["alpha"]
                        dropped = (mask < 0.5)
                        rel = (alpha_full * dropped.float()).sum(-1)
                        rel_thresh = alpha_full.mean(dim=-1)
                        keep = rel > rel_thresh
                    if keep.any():
                        pf = loss_fn_none(
                            out_full["logits"][keep], y[keep]).mean()
                        ps = loss_fn_none(
                            out_sub["logits"][keep], y[keep]).mean()
                        l_rmf = reliability_aware_mfl_loss(
                            pf, ps, margin=cfg.rmf_margin)
                        total = total + cfg.lambda_rmf * warmup * l_rmf
                        parts["rmf"] = float(l_rmf.item())

        # ----------------- PC-SST transport (uniform | barycentric) ---------
        if cfg.enable_pc_sst and model.train_subj_ids.numel() >= 2:
            tracker: Optional[EMASubjectLossTracker] = ctx.get("ema_tracker")
            ema_vec = (tracker.vector().to(x.device)
                       if tracker is not None else None)
            if cfg.transport_kind == "barycentric":
                x_t, _ = smooth_tail_barycentric_transport(
                    x, subj,
                    all_baselines=model.all_baselines,
                    all_styles=model.all_styles,
                    training_subjects=model.train_subj_ids,
                    style_encoder=model.style_encoder,
                    film_head=model.film,
                    rho=cfg.pcsst_rho,
                    tau=cfg.pcsst_tau,
                    eta_loss=cfg.pcsst_eta_loss,
                    use_film=cfg.pcsst_use_film,
                    warp_strength=cfg.pcsst_warp,
                    time_warp=cfg.pcsst_time_warp,
                    ema_loss_per_subj=ema_vec,
                )
            else:
                # PC-SSTNet's uniform target sampling: same recipe that
                # produced the published 77.95 % AccW.
                x_t, _ = pc_sst_transport(
                    x, subj,
                    all_baselines=model.all_baselines,
                    all_styles=model.all_styles,
                    training_subjects=model.train_subj_ids,
                    style_encoder=model.style_encoder,
                    film_head=model.film,
                    warp_strength=cfg.pcsst_warp,
                    time_warp=cfg.pcsst_time_warp,
                    use_film=cfg.pcsst_use_film,
                    hard_sampling=False,
                )
            out_t = model.forward_full(x_t)
            # Tail-aware S-DRO on transported per-sample loss
            if cfg.enable_sdro:
                per_t = loss_fn_none(out_t["logits"], y)
                if tracker is not None:
                    l_sdro = tail_aware_subject_loss(
                        per_t, subj, tracker,
                        alpha=cfg.cvar_alpha,
                        lambda_var=cfg.tail_lambda_var,
                    )
                else:
                    per_subj = per_subject_mean(per_t, subj)
                    cv = subject_cvar(per_subj, alpha=cfg.cvar_alpha)
                    var = (per_subj.var(unbiased=False)
                           if per_subj.numel() >= 2
                           else per_subj.new_zeros(()))
                    l_sdro = cv + cfg.tail_lambda_var * var
                total = total + cfg.lambda_sdro * warmup * l_sdro
                parts["sdro"] = float(l_sdro.item())

            # Consistency on the trunk feature h (classifier-relevant)
            if cfg.enable_disent and cfg.lambda_cons > 0:
                l_cons = consistency_loss(
                    out_full["h"], out_t["h"], mode="l2_norm")
                total = total + cfg.lambda_cons * warmup * l_cons
                parts["cons"] = float(l_cons.item())

            # Cross-subject SupCon on the trunk feature h
            if cfg.enable_disent and cfg.use_supcon and cfg.lambda_supcon > 0:
                l_sup = cross_subject_supcon_loss(
                    out_full["h"], out_t["h"], y, subj,
                    temperature=cfg.supcon_temperature,
                )
                total = total + cfg.lambda_supcon * warmup * l_sup
                parts["supcon"] = float(l_sup.item())

            # Phy-loss preservation
            if cfg.enable_phy and cfg.lambda_phy > 0:
                phy_cfg = PhyLossConfig(
                    psd_weight=cfg.phy_psd_weight,
                    rpeak_weight=0.0,
                    n_fft=cfg.phy_n_fft,
                    psd_margin=cfg.phy_margin,
                )
                l_phy = phy_loss(x, x_t, list(cfg.modalities),
                                  cfg.fs, phy_cfg)
                total = total + cfg.lambda_phy * warmup * l_phy
                parts["phy"] = float(l_phy.item())

        # --------------- Subject independence on h (cHSIC) -----------------
        # We apply cHSIC to the trunk feature ``h`` (the classifier's input)
        # so the regulariser actually shapes the prediction-relevant space.
        # The lower-dim ``z_c`` is reserved for analysis / leakage probes.
        if cfg.enable_disent and model.train_subj_ids.numel() >= 2:
            local = map_global_to_local(subj, model.train_subj_ids)
            if cfg.use_chsic:
                l_h = class_conditional_hsic_loss(
                    out_full["h"], local, y,
                    int(model.train_subj_ids.numel()),
                    int(cfg.num_classes),
                )
                total = total + cfg.lambda_chsic * warmup * l_h
                parts["chsic"] = float(l_h.item())
            else:
                l_h = hsic_subject_loss(
                    out_full["h"], local,
                    int(model.train_subj_ids.numel()))
                total = total + cfg.lambda_chsic * warmup * l_h
                parts["hsic"] = float(l_h.item())

        # --------------- Style-branch subject prediction (push subj into z_s) -
        if cfg.enable_disent and cfg.lambda_style_subj > 0 and \
                model.train_subj_ids.numel() >= 2:
            local = map_global_to_local(subj, model.train_subj_ids)
            valid = local >= 0
            if int(valid.sum()) >= 2:
                logits_s = model.subj_style_head(out_full["z_s"][valid])
                l_subj_style = F.cross_entropy(logits_s, local[valid])
                total = total + cfg.lambda_style_subj * warmup * l_subj_style
                parts["subj_style"] = float(l_subj_style.item())

        return total, parts

    return step


# ---------------------------------------------------------------------------
# Runner factory: returns the kwargs dict for run_loso_blind
# ---------------------------------------------------------------------------
def make_rats_blind_runner(
    cfg: RATSConfig,
    cache_path: str,
    K_subj: int = 8,
    M_per: int = 8,
    use_group_balanced: Optional[bool] = None,
    style_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if style_cache is None:
        style_cache = precompute_styles_for_rats(cache_path)
    z_raw_np = style_cache["z_raw"]
    z_dim = z_raw_np.shape[1]
    if use_group_balanced is None:
        use_group_balanced = not bool(cfg.use_ema_sdro)

    def model_fn(d, num_classes, fs, modalities, fold_info):
        n_train = int(len(fold_info["train_subj_ids"]))
        local_cfg = RATSConfig(**{**asdict(cfg),
                                  "num_classes": num_classes,
                                  "fs": fs,
                                  "modalities": tuple(modalities)})
        return RATSPhysioNet(local_cfg, z_dim=z_dim,
                              n_train_subjects=n_train)

    def setup_fold_fn(model: RATSPhysioNet, fold_info: Dict[str, Any]) -> None:
        train_idx = fold_info["train_subj_ids"]
        train_idx_np = (train_idx.detach().cpu().numpy()
                        if isinstance(train_idx, Tensor)
                        else np.asarray(train_idx))
        normalizer = fit_style_normalizer(z_raw_np[train_idx_np])
        z_norm = apply_imputation(
            normalizer.transform(z_raw_np), normalizer)
        all_styles = torch.from_numpy(z_norm).float()
        all_baselines = fold_info["all_baselines"].float()
        train_subj_ids = (train_idx if isinstance(train_idx, Tensor)
                          else torch.tensor(train_idx_np, dtype=torch.long))
        model.attach_fold_buffers(all_baselines, all_styles, train_subj_ids)

    def train_loader_fn(train_ds: WESADDataset, train_cfg, ctx_extra):
        if not use_group_balanced or cfg.use_ema_sdro:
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
        ctx: Dict[str, Any] = {
            "modalities": fold_info["modalities"],
            "fs": fold_info["fs"],
        }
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
        "train_step_fn": make_rats_train_step(cfg),
    }


__all__ = [
    "make_rats_blind_runner",
    "make_rats_train_step",
    "precompute_styles_for_rats",
]
