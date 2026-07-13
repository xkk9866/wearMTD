"""
Unified strict blind LOSO runner.

This is the single entry point for the paper's main comparison table.
Every method is trained under the *same* nested blind LOSO protocol
(``src.training.blind_loso.run_loso_blind``) with the same epoch budget,
early stopping, label smoothing, and (no) TTA policy.

Usage
-----
    python experiments/strict_blind_loso.py --task 3class --seeds 0 1 2 3 4
    python experiments/strict_blind_loso.py --models pcsstnet csstnet cnn_bilstm

Methods covered
---------------
    pcsstnet     -- the canonical PC-SSTNet (PC-SST + cross-subject
                    SupCon + class-conditional HSIC + tail-aware
                    subject risk + soft-margin physiological
                    preservation)
    csstnet      -- mean/std style transfer baseline (sample-DR + SIR)
                    re-evaluated under the same blind protocol; serves
                    as the closest non-canonical comparator
    cnn_bilstm   -- plain CNN-BiLSTM (Malviya 2022)
    transformer  -- Transformer baseline (Oliver 2025)
    resnet1d     -- ResNet1D baseline
    mamba        -- Mamba-Lite baseline
    irm          -- Invariant Risk Minimisation (Arjovsky 2019)
    groupdro     -- GroupDRO (Sagawa 2020)
    coral        -- Deep CORAL (Sun 2016)

Artefacts
---------
    {result_dir}/{method}_{task}_s{seed}/fold_XX.npy
    {result_dir}/{method}_{task}_s{seed}/summary.json
    {result_dir}/{method}_{task}_s{seed}/per_fold_meta.json   (audit trail)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.baselines.cnn_bilstm import CNNBiLSTM
from src.baselines.inceptiontime import InceptionTimeBaseline
from src.baselines.itransformer import iTransformer
from src.baselines.mamba_lite import MambaLite
from src.baselines.patchtst import PatchTSTBaseline
from src.baselines.resnet1d import ResNet1D
from src.baselines.tcn import TCNBaseline
from src.baselines.transformer import TransformerBaseline
from src.method.model import CSSTNet
from src.method.pcsst_runner import (
    make_pcsstnet_blind_runner,
    precompute_styles,
)
from src.method.pcsstnet import PCSSTNetConfig
from src.method.rats import RATSConfig
from src.method.rats_runner import (
    make_rats_blind_runner,
    precompute_styles_for_rats,
)
from src.training.blind_loso import (
    BlindLOSOConfig,
    default_train_step,
    run_loso_blind,
)
from src.training.dg_steps import DGStepConfig, make_dg_step


class _TeacherProbDataset(Dataset):
    """Dataset wrapper that emits the precomputed (PC, LPTR) teacher
    probabilities alongside each window.  ``pcsstnet`` consumes the PC and
    LPTR teachers directly, so it can either fuse them with a fixed
    coefficient or compute a per-sample adaptive Pareto weight."""

    def __init__(self, base, teacher_pc: np.ndarray, teacher_lp: np.ndarray):
        self.base = base
        self.teacher_pc = teacher_pc.astype(np.float32)
        self.teacher_lp = teacher_lp.astype(np.float32)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, b, y, s = self.base[idx]
        return (x, b, y, s,
                torch.from_numpy(self.teacher_pc[idx]),
                torch.from_numpy(self.teacher_lp[idx]))


def _load_subject_teacher_probs(subject: int, seed: int, task: str = "3class") -> Tuple[np.ndarray, np.ndarray]:
    """Return the strict out-of-subject (PC, LPTR) teacher probabilities."""
    pc = ROOT / "results" / "blind" / f"pcsstnet_{task}_s{seed}" / f"fold_{subject:02d}.npy"
    lp = ROOT / "results" / "blind_lptr" / f"pcsst_lptr_light_{task}_s{seed}" / f"fold_{subject:02d}.npy"
    d_pc = np.load(pc, allow_pickle=True).item()
    d_lp = np.load(lp, allow_pickle=True).item()
    if not np.array_equal(d_pc["y_true"], d_lp["y_true"]):
        raise RuntimeError(f"teacher fold mismatch for subject {subject}")
    return d_pc["y_prob"].astype(np.float32), d_lp["y_prob"].astype(np.float32)


def _teacher_probs_for_dataset(ds, seed: int, task: str = "3class") -> Tuple[np.ndarray, np.ndarray]:
    """Per-window stacked teacher probabilities (one PC array, one LPTR array)."""
    per_subject = {
        int(s): _load_subject_teacher_probs(int(s), seed, task=task)
        for s in sorted(set(int(v) for v in ds.subj.tolist()))
    }
    counters = {s: 0 for s in per_subject}
    pc_out, lp_out = [], []
    for s_raw in ds.subj:
        s = int(s_raw)
        i = counters[s]
        pc_out.append(per_subject[s][0][i])
        lp_out.append(per_subject[s][1][i])
        counters[s] += 1
    return (np.asarray(pc_out, dtype=np.float32),
            np.asarray(lp_out, dtype=np.float32))


# ---------------------------------------------------------------------------
# Plain model factories  (signature: (d, num_classes, fs, modalities))
# ---------------------------------------------------------------------------
def _csstnet(d, nc, fs, mods):
    return CSSTNet(d=d, num_classes=nc)


def _cnn_bilstm(d, nc, fs, mods):
    return CNNBiLSTM(d=d, num_classes=nc)


def _transformer(d, nc, fs, mods):
    return TransformerBaseline(d=d, num_classes=nc)


def _resnet(d, nc, fs, mods):
    return ResNet1D(d=d, num_classes=nc)


def _mamba(d, nc, fs, mods):
    return MambaLite(d=d, num_classes=nc)


def _itransformer(d, nc, fs, mods):
    return iTransformer(d=d, num_classes=nc)


def _tcn(d, nc, fs, mods):
    return TCNBaseline(d=d, num_classes=nc)


def _inceptiontime(d, nc, fs, mods):
    return InceptionTimeBaseline(d=d, num_classes=nc)


def _patchtst(d, nc, fs, mods):
    return PatchTSTBaseline(d=d, num_classes=nc)


PLAIN_MODELS = {
    "csstnet":     _csstnet,
    "cnn_bilstm":  _cnn_bilstm,
    "transformer": _transformer,
    "resnet1d":    _resnet,
    "mamba":       _mamba,
    "itransformer": _itransformer,
    "tcn":         _tcn,
    "inceptiontime": _inceptiontime,
    "patchtst":    _patchtst,
}


DG_METHODS = ("irm", "groupdro", "coral")


# ---------------------------------------------------------------------------
# Method dispatcher
# ---------------------------------------------------------------------------
def run_method(method: str, args, seed: int) -> Path:
    name = f"{method}_{args.task}_s{seed}"
    print(f"\n{'='*72}\n  [strict-blind] {name}\n{'='*72}", flush=True)

    if method == "rats":
        rcfg = RATSConfig(
            num_classes=3 if args.task == "3class" else 2,
            fs=args.fs,
            modalities=("ECG", "EDA", "Resp"),
            lambda_cons=args.lambda_cons,
            lambda_chsic=args.lambda_hsic,
            lambda_supcon=args.lambda_supcon,
            lambda_phy=args.lambda_phy,
            lambda_sdro=args.lambda_sdro,
            lambda_rmf=args.lambda_rmf,
            lambda_style_subj=args.lambda_style_subj,
            cvar_alpha=args.cvar_alpha,
            tail_lambda_var=args.tail_lambda_var,
            phy_margin=args.phy_margin,
            supcon_temperature=args.supcon_temperature,
            pcsst_rho=args.pcsst_rho,
            pcsst_use_film=not args.no_film,
            enable_gate=not args.no_gate,
            enable_modality_dropout=not args.no_mod_dropout,
            modality_dropout_p=args.mod_dropout_p,
            use_chsic=not args.no_chsic,
            use_supcon=not args.no_supcon,
            enable_pc_sst=not args.disable_pc_sst,
            enable_disent=not args.disable_disentangle,
            enable_phy=not args.disable_phy,
            enable_sdro=not args.disable_sdro,
        )
        train_cfg = BlindLOSOConfig(
            cache_path=args.cache, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0,
            tta_gauges=0,
            label_smoothing=args.label_smoothing,
            early_stop_patience=args.early_stop_patience,
            inner_val_offset=args.inner_val_offset,
            max_folds=args.max_folds,
        )
        if not hasattr(run_method, "_rats_style_cache"):
            run_method._rats_style_cache = precompute_styles_for_rats(args.cache)
        kwargs = make_rats_blind_runner(
            rcfg, args.cache,
            K_subj=args.K_subj, M_per=args.M_per,
            use_group_balanced=None,
            style_cache=run_method._rats_style_cache,
        )
        run_loso_blind(
            name=name, cfg=train_cfg, result_dir=args.result_dir,
            resume=not args.no_resume, **kwargs,
        )
        return Path(args.result_dir) / name

    pmt_methods = {
        "pcsst_pmt_student",
        "pcsst_pmt_adaptive",
        "pcsst_pmt_cbce",
        "pcsst_pmt_tailkd",
        "pcsst_pmt_meankd",
        "pcsst_pmt_v2",
        "pcsst_pmt_v2_adaptive",
        "pcsst_pmt_v3",
    }
    if method in ({"pcsstnet", "pcsst_lptr", "pcsst_lptr_light"} | pmt_methods):
        is_pmt = method in pmt_methods
        is_lptr = method in {"pcsst_lptr", "pcsst_lptr_light"} | pmt_methods
        lptr_weight = (0.1 if method in {"pcsst_lptr_light"} | pmt_methods
                       else args.lambda_transport_cls)
        # PMT-LPTR-v2 module switches.
        cbce_w = float(args.lambda_cbce_trans) if method in {
            "pcsst_pmt_cbce",
            "pcsst_pmt_v2",
            "pcsst_pmt_v2_adaptive",
            "pcsst_pmt_v3",
        } else 0.0
        tail_kd_w = float(args.lambda_tail_kd) if method in {
            "pcsst_pmt_tailkd",
            "pcsst_pmt_v2",
            "pcsst_pmt_v2_adaptive",
            "pcsst_pmt_v3",
        } else 0.0
        mean_kd_w = float(args.lambda_mean_kd) if method in {
            "pcsst_pmt_meankd",
            "pcsst_pmt_v2",
            "pcsst_pmt_v2_adaptive",
            "pcsst_pmt_v3",
        } else 0.0
        adaptive_alpha = method in {
            "pcsst_pmt_adaptive",
            "pcsst_pmt_v2_adaptive",
        }
        is_v3 = method == "pcsst_pmt_v3"
        pc_cfg = PCSSTNetConfig(
            d=3, num_classes=3 if args.task == "3class" else 2,
            fs=args.fs, modalities=("ECG", "EDA", "Resp"),
            lambda_cons=args.lambda_cons, lambda_adv=args.lambda_adv,
            lambda_sdro=args.lambda_sdro, lambda_phy=args.lambda_phy,
            lambda_hsic=args.lambda_hsic,
            lambda_supcon=args.lambda_supcon,
            lambda_transport_cls=(lptr_weight if is_lptr else 0.0),
            lambda_pmt_kd=(args.lambda_pmt_kd if is_pmt else 0.0),
            lambda_cbce_trans=cbce_w,
            lambda_tail_kd=tail_kd_w,
            tail_kd_soft_mask=not args.tail_kd_hard_mask,
            tail_kd_a=args.tail_kd_a,
            tail_kd_b=args.tail_kd_b,
            lambda_mean_kd=mean_kd_w,
            mean_kd_entropy_tau=args.mean_kd_entropy_tau,
            pmt_kd_temperature=args.pmt_kd_temperature,
            pmt_adaptive_alpha=adaptive_alpha,
            pmt_alpha_base=args.pmt_alpha,
            pmt_alpha_beta_entropy=args.pmt_adaptive_beta_h,
            pmt_alpha_beta_disagree=args.pmt_adaptive_beta_kl,
            pmt_alpha_floor=args.pmt_adaptive_floor,
            pmt_alpha_ceil=args.pmt_adaptive_ceil,
            cbce_focal_gamma=(args.cbce_focal_gamma if is_v3 else 0.0),
            tail_kd_margin=(args.tail_kd_margin if is_v3 else 0.0),
            mean_kd_gate_sharpness=(args.mean_kd_gate_sharpness
                                    if is_v3 else 0.0),
            kd_confidence_gate=(bool(args.kd_confidence_gate)
                                if is_v3 else False),
            sdro_rho=args.sdro_rho,
            cvar_alpha=args.cvar_alpha,
            tail_lambda_var=args.tail_lambda_var,
            tail_tau=args.tail_tau,
            phy_margin=args.phy_margin,
            hard_eta_dist=args.hard_eta_dist,
            hard_beta_loss=args.hard_beta_loss,
            supcon_temperature=args.supcon_temperature,
            use_film=not args.no_film,
            hard_transport=bool(args.hard_transport and not args.no_hard_transport),
            use_tail_aware=not args.no_tail_aware,
            use_chsic=not args.no_chsic,
            use_supcon=not args.no_supcon,
            enable_pc_sst=not args.disable_pc_sst,
            enable_disentangle=not args.disable_disentangle,
            enable_phy=not args.disable_phy,
            enable_sdro=not args.disable_sdro,
        )
        train_cfg = BlindLOSOConfig(
            cache_path=args.cache, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0,
            tta_gauges=args.pcsst_tta_gauges,
            label_smoothing=args.label_smoothing,
            early_stop_patience=args.early_stop_patience,
            inner_val_offset=args.inner_val_offset,
            max_folds=args.max_folds,
        )
        if not hasattr(run_method, "_style_cache"):
            run_method._style_cache = precompute_styles(args.cache)
        kwargs = make_pcsstnet_blind_runner(
            pc_cfg, args.cache,
            K_subj=args.K_subj, M_per=args.M_per,
            use_group_balanced=None,
            style_cache=run_method._style_cache,
        )
        if is_pmt:
            _pmt_task = args.task
            def _pmt_train_loader_fn(train_ds, train_cfg, ctx_extra):
                pc_probs, lp_probs = _teacher_probs_for_dataset(
                    train_ds, int(train_cfg.seed), task=_pmt_task)
                wrapped = _TeacherProbDataset(train_ds, pc_probs, lp_probs)
                # The PMT student uses the standard shuffled loader so
                # teacher probabilities stay index-aligned with windows.
                return DataLoader(
                    wrapped, batch_size=train_cfg.batch_size, shuffle=True,
                    num_workers=0, pin_memory=True,
                )

            kwargs["train_loader_fn"] = _pmt_train_loader_fn
        run_loso_blind(
            name=name, cfg=train_cfg, result_dir=args.result_dir,
            resume=not args.no_resume, **kwargs,
        )
        return Path(args.result_dir) / name

    if method == "csstnet":
        # mean/std style-transfer baseline (sample-level DR + SIR), run
        # under the same strict-blind protocol as a comparator.
        train_cfg = BlindLOSOConfig(
            cache_path=args.cache, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=args.alpha_csst, csst_warp=args.csst_warp,
            lambda_sir=args.lambda_sir, dro_rho=args.dro_rho,
            tta_gauges=args.tta_gauges,
            label_smoothing=args.label_smoothing,
            early_stop_patience=args.early_stop_patience,
            inner_val_offset=args.inner_val_offset,
            max_folds=args.max_folds,
        )
        run_loso_blind(
            model_fn=_csstnet, name=name, cfg=train_cfg,
            result_dir=args.result_dir, resume=not args.no_resume,
            train_step_fn=default_train_step,
        )
        return Path(args.result_dir) / name

    if method in PLAIN_MODELS:
        train_cfg = BlindLOSOConfig(
            cache_path=args.cache, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0,
            tta_gauges=0,
            label_smoothing=args.label_smoothing,
            early_stop_patience=args.early_stop_patience,
            inner_val_offset=args.inner_val_offset,
            max_folds=args.max_folds,
        )
        run_loso_blind(
            model_fn=PLAIN_MODELS[method], name=name, cfg=train_cfg,
            result_dir=args.result_dir, resume=not args.no_resume,
        )
        return Path(args.result_dir) / name

    if method in DG_METHODS:
        train_cfg = BlindLOSOConfig(
            cache_path=args.cache, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0,
            tta_gauges=0,
            label_smoothing=args.label_smoothing,
            early_stop_patience=args.early_stop_patience,
            inner_val_offset=args.inner_val_offset,
            max_folds=args.max_folds,
        )
        dg_cfg = DGStepConfig(method=method,
                              irm_lambda=args.irm_lambda,
                              irm_anneal_epochs=args.irm_anneal,
                              dro_eta=args.dro_eta,
                              coral_lambda=args.coral_lambda)
        run_loso_blind(
            model_fn=_cnn_bilstm, name=name, cfg=train_cfg,
            result_dir=args.result_dir, resume=not args.no_resume,
            train_step_fn=make_dg_step(dg_cfg),
        )
        return Path(args.result_dir) / name

    raise ValueError(f"unknown method: {method}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["3class", "2class"], default="3class")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--models", nargs="+", default=[
        "pcsstnet", "csstnet",
        "cnn_bilstm", "transformer", "resnet1d", "mamba", "itransformer",
        "tcn", "inceptiontime", "patchtst",
        "irm", "groupdro", "coral",
    ])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--early_stop_patience", type=int, default=12)
    p.add_argument("--cache", type=str, default="data/processed/wesad_cache.npz")
    p.add_argument("--device", default="cuda")
    p.add_argument("--result_dir", type=str, default="results/blind")
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--inner_val_offset", type=int, default=1)
    p.add_argument("--fs", type=int, default=64)
    p.add_argument("--max_folds", type=int, default=0,
                   help="0 = full LOSO; >0 stops after the first N folds "
                        "(smoke-run validation only).")

    # CSST-Net (mean/std style transfer comparator) hyperparameters
    p.add_argument("--alpha_csst", type=float, default=1.0)
    p.add_argument("--csst_warp", type=float, default=0.05)
    p.add_argument("--lambda_sir", type=float, default=0.1)
    p.add_argument("--dro_rho", type=float, default=5.0)
    p.add_argument("--tta_gauges", type=int, default=4)

    # PC-SSTNet hyperparameters
    p.add_argument("--lambda_cons", type=float, default=1.0)
    p.add_argument("--lambda_adv", type=float, default=0.5)
    p.add_argument("--lambda_sdro", type=float, default=1.0)
    p.add_argument("--lambda_phy", type=float, default=0.2)
    p.add_argument("--lambda_hsic", type=float, default=1.0)
    p.add_argument("--lambda_supcon", type=float, default=0.5)
    p.add_argument("--lambda_transport_cls", type=float, default=0.1,
                   help="LPTR transported-view CE weight.")
    p.add_argument("--pmt_alpha", type=float, default=0.4,
                   help="PMT student teacher fusion weight (or adaptive base).")
    p.add_argument("--lambda_pmt_kd", type=float, default=0.5,
                   help="PMT student KL weight to fused teacher probabilities.")
    p.add_argument("--pmt_kd_temperature", type=float, default=1.0)
    p.add_argument("--pmt_adaptive_beta_h", type=float, default=0.4,
                   help="PMT-adaptive teacher-entropy slope.")
    p.add_argument("--pmt_adaptive_beta_kl", type=float, default=0.4,
                   help="PMT-adaptive teacher-disagreement slope.")
    p.add_argument("--pmt_adaptive_floor", type=float, default=0.2)
    p.add_argument("--pmt_adaptive_ceil", type=float, default=0.8)
    p.add_argument("--lambda_cbce_trans", type=float, default=0.03,
                   help="Module B: class-balanced CE on transported view "
                        "(weight; recommended 0.03 on WESAD chest 3-class).")
    p.add_argument("--lambda_tail_kd", type=float, default=0.10,
                   help="Module A: agreement-gated TailKD weight "
                        "(recommended 0.05 ~ 0.20).")
    p.add_argument("--tail_kd_hard_mask", action="store_true",
                   help="Module A: use hard 0/1 indicator instead of "
                        "the default sigmoid soft mask.")
    p.add_argument("--tail_kd_a", type=float, default=8.0,
                   help="Module A soft-mask slope on the posterior gap.")
    p.add_argument("--tail_kd_b", type=float, default=4.0,
                   help="Module A soft-mask slope on the entropy gap.")
    p.add_argument("--lambda_mean_kd", type=float, default=0.20,
                   help="Module D: confidence-gated MeanKD weight "
                        "(anchors student to PC teacher on easy samples).")
    p.add_argument("--mean_kd_entropy_tau", type=float, default=0.6,
                   help="Module D entropy threshold (fraction of log K).")
    # PMT-LPTR-v3 low-risk extensions (default off; enabled only when
    # ``--method pcsst_pmt_v3`` is used).  See the manuscript for the
    # theoretical motivation behind each.
    p.add_argument("--cbce_focal_gamma", type=float, default=0.0,
                   help="Module B focal-lite exponent (0 = V2 behaviour, "
                        "0.25-0.5 = mild focal).")
    p.add_argument("--tail_kd_margin", type=float, default=0.0,
                   help="Margin inside Module A's sigmoid gate (0 = V2).")
    p.add_argument("--mean_kd_gate_sharpness", type=float, default=0.0,
                   help="Sigmoid sharpness for Module D's gate; 0 = V2 "
                        "hard threshold, 5-10 = soft (PMT-LPTR-v3).")
    p.add_argument("--kd_confidence_gate", action="store_true",
                   help="Weight the Pareto-teacher KD by 1 - H(q)/log(K) "
                        "(PMT-LPTR-v3 confidence gate).")
    p.add_argument("--sdro_rho", type=float, default=1.0)
    p.add_argument("--cvar_alpha", type=float, default=0.3)
    p.add_argument("--tail_lambda_var", type=float, default=0.5)
    p.add_argument("--tail_tau", type=float, default=0.7,
                   help="PCSST hybrid-tail softmax temperature.")
    p.add_argument("--phy_margin", type=float, default=0.3)
    p.add_argument("--hard_eta_dist", type=float, default=1.5)
    p.add_argument("--hard_beta_loss", type=float, default=1.0)
    p.add_argument("--supcon_temperature", type=float, default=0.1)
    p.add_argument("--K_subj", type=int, default=8)
    p.add_argument("--M_per", type=int, default=8)
    p.add_argument("--pcsst_tta_gauges", type=int, default=0,
                   help="TTA rounds for PC-SSTNet (uses model.transport). "
                        "Default 0: cross-subject transport at test time "
                        "introduces a train/test style mismatch on a "
                        "15-subject panel, so PC-SSTNet is reported "
                        "without TTA in the main table.")
    p.add_argument("--no_film", action="store_true")
    p.add_argument("--hard_transport", action="store_true",
                   help="Enable high-variance hard target sampling as an ablation.")
    p.add_argument("--no_hard_transport", action="store_true",
                   help="Legacy compatibility flag; hard transport is off by default.")
    p.add_argument("--no_tail_aware", action="store_true")
    p.add_argument("--no_chsic", action="store_true",
                   help="Use marginal HSIC instead of class-conditional HSIC.")
    p.add_argument("--no_supcon", action="store_true")
    p.add_argument("--disable_pc_sst", action="store_true")
    p.add_argument("--disable_disentangle", action="store_true")
    p.add_argument("--disable_phy", action="store_true")
    p.add_argument("--disable_sdro", action="store_true")

    # RATS-PhysioNet hyperparameters
    p.add_argument("--lambda_rmf", type=float, default=0.3)
    p.add_argument("--lambda_style_subj", type=float, default=0.5)
    p.add_argument("--pcsst_rho", type=float, default=0.6)
    p.add_argument("--mod_dropout_p", type=float, default=0.3)
    p.add_argument("--no_gate", action="store_true",
                   help="RATS only: disable reliability gate (uniform).")
    p.add_argument("--no_mod_dropout", action="store_true")

    # DG hyperparameters
    p.add_argument("--irm_lambda", type=float, default=1.0)
    p.add_argument("--irm_anneal", type=int, default=2)
    p.add_argument("--dro_eta", type=float, default=1.0)
    p.add_argument("--coral_lambda", type=float, default=1.0)

    args = p.parse_args()

    for seed in args.seeds:
        for m in args.models:
            run_method(m, args, seed)


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
