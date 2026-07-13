"""
Component-wise ablation matrix for the canonical PC-SSTNet.

Each row swaps one component of the Full configuration and runs under
the same nested blind LOSO protocol so the table is directly comparable
to the main result.

Rows (every row that does not say otherwise removes / replaces exactly
one component):

    full              -- canonical PC-SSTNet (all components on)
    no_pcsst          -- disable the PC-SST transport entirely
    no_film           -- analytical PC-SST only (drop FiLM residual)
    no_hard_transport -- uniform target sampling instead of hard transport
    no_disent         -- drop subject-independence + consistency + supcon
    no_chsic          -- replace class-conditional HSIC by marginal HSIC
    no_supcon         -- drop the cross-subject supervised contrastive loss
    no_tail_aware     -- drop the per-subject variance term in the
                         subject risk (CVaR-only)
    no_sdro           -- drop the subject-level worst-case objective
                         entirely (plain CE on the transported pass)
    no_phy            -- drop the soft-margin physiological preservation
    use_grl           -- subject independence via GRL+CE adversarial
                         instead of any HSIC-style penalty
    use_groupsampler  -- replace the EMA tracker by a group-balanced
                         batch sampler
    csstnet           -- mean/std style-transfer baseline
                         (no PC-SST, no disent., no SupCon), run under
                         the same blind protocol for direct comparison

Each row writes a result directory under ``--result_dir`` that the
aggregator picks up.
"""
from __future__ import annotations

import argparse
import os
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.method.pcsstnet import PCSSTNetConfig
from src.method.pcsst_runner import (
    make_pcsstnet_blind_runner,
    precompute_styles,
)
from src.method.model import CSSTNet
from src.training.blind_loso import (
    BlindLOSOConfig,
    default_train_step,
    run_loso_blind,
)


def _csstnet(d, nc, fs, mods):
    return CSSTNet(d=d, num_classes=nc)


def _ablation_rows() -> Dict[str, Dict]:
    """Map row name -> overrides on PCSSTNetConfig (or sentinel for the
    csstnet baseline)."""
    return {
        "full":              {},
        "no_pcsst":          {"enable_pc_sst": False},
        "no_film":           {"use_film": False},
        "use_hard":          {"hard_transport": True},   # hard target sampling on
        "no_disent":         {"enable_disentangle": False},
        "no_chsic":          {"use_chsic": False, "use_hsic": True},
        "no_supcon":         {"use_supcon": False},
        "no_tail_aware":     {"use_tail_aware": False},
        "no_sdro":           {"enable_sdro": False},
        "no_phy":            {"enable_phy": False},
        "use_grl":           {"use_chsic": False, "use_hsic": False},
        "use_groupsampler":  {"use_ema_sdro": False},
        "csstnet":           {"_use_csstnet_only": True},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["3class", "2class"], default="3class")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--rows", nargs="+", default=list(_ablation_rows().keys()))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--early_stop_patience", type=int, default=12)
    p.add_argument("--inner_val_offset", type=int, default=1)
    p.add_argument("--cache", type=str, default="data/processed/wesad_cache.npz")
    p.add_argument("--device", default="cuda")
    p.add_argument("--result_dir", type=str, default="results/blind/ablation")
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--max_folds", type=int, default=0)
    p.add_argument("--pcsst_tta_gauges", type=int, default=0)
    args = p.parse_args()

    rows = _ablation_rows()
    style_cache = precompute_styles(args.cache)
    nc = 3 if args.task == "3class" else 2

    base_pc = PCSSTNetConfig(
        d=3, num_classes=nc, fs=64, modalities=("ECG", "EDA", "Resp"),
    )

    for row_name in args.rows:
        if row_name not in rows:
            print(f"[warn] unknown row '{row_name}', skipping.")
            continue
        overrides = rows[row_name]
        for seed in args.seeds:
            tag = f"abl_{row_name}_{args.task}_s{seed}"
            print(f"\n{'='*72}\n  [ablation]  {tag}\n{'='*72}", flush=True)
            tta_for_row = args.pcsst_tta_gauges
            if overrides.get("_use_csstnet_only"):
                tta_for_row = 0  # the csstnet row uses its own legacy TTA path
            train_cfg = BlindLOSOConfig(
                cache_path=args.cache, task=args.task, device=args.device,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                seed=seed,
                label_smoothing=args.label_smoothing,
                early_stop_patience=args.early_stop_patience,
                inner_val_offset=args.inner_val_offset,
                alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0,
                tta_gauges=tta_for_row,
                max_folds=args.max_folds,
            )

            if overrides.get("_use_csstnet_only"):
                csst_cfg = BlindLOSOConfig(**asdict(train_cfg))
                csst_cfg.alpha_csst = 1.0
                csst_cfg.csst_warp = 0.05
                csst_cfg.lambda_sir = 0.1
                csst_cfg.dro_rho = 5.0
                csst_cfg.tta_gauges = 0
                run_loso_blind(
                    model_fn=_csstnet, name=tag, cfg=csst_cfg,
                    result_dir=args.result_dir,
                    resume=not args.no_resume,
                    train_step_fn=default_train_step,
                )
                continue

            pc_cfg = PCSSTNetConfig(**{**asdict(base_pc), **overrides})
            kwargs = make_pcsstnet_blind_runner(
                pc_cfg, args.cache,
                K_subj=8, M_per=8,
                use_group_balanced=None,
                style_cache=style_cache,
            )
            run_loso_blind(
                name=tag, cfg=train_cfg, result_dir=args.result_dir,
                resume=not args.no_resume, **kwargs,
            )


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
