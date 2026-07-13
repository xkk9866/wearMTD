"""
Missing-modality robustness experiment.

Wearable deployments routinely lose channels: an ECG patch becomes loose,
the EDA electrode dries out, the chest strap shifts.  The blind protocol
should still produce a usable model.  This experiment reruns strict blind
LOSO over every meaningful subset of the three primary WESAD chest
modalities and reports how performance degrades:

    * ECG only
    * EDA only
    * Resp only
    * ECG + EDA
    * ECG + Resp
    * EDA + Resp
    * ECG + EDA + Resp (the full-modality reference)

For each subset we materialise a derived cache (a thin view of the full
``wesad_cache.npz`` that selects only the relevant channels), run blind
LOSO with PC-SSTNet and (optionally) the strongest baselines, and dump
the same ``summary.json`` as ``strict_blind_loso.py``.

The goal is to support Tab. \ref{tab:missing-modality} of the paper and
substantiate the "wearable robustness" claim in §1.

Usage
-----
    # PC-SSTNet on every subset, single seed
    python experiments/missing_modality.py --models pcsstnet

    # Compare PC-SSTNet vs CSST-Net (mean/std baseline) vs CNN-BiLSTM
    python experiments/missing_modality.py \
        --models pcsstnet csstnet cnn_bilstm \
        --subsets ECG EDA
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch.nn as nn

from src.baselines.cnn_bilstm import CNNBiLSTM
from src.baselines.resnet1d import ResNet1D
from src.method.model import CSSTNet
from src.method.pcsstnet import PCSSTNetConfig
from src.method.pcsst_runner import (
    make_pcsstnet_blind_runner,
    precompute_styles,
)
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


# ---------------------------------------------------------------------------
# Modality subset enumeration
# ---------------------------------------------------------------------------
DEFAULT_SUBSETS: List[List[str]] = [
    ["ECG"],
    ["EDA"],
    ["Resp"],
    ["ECG", "EDA"],
    ["ECG", "Resp"],
    ["EDA", "Resp"],
    ["ECG", "EDA", "Resp"],
]


def _subset_tag(subset: Sequence[str]) -> str:
    return "+".join(subset)


def _materialize_subset_cache(
    full_cache: str,
    subset: Sequence[str],
    out_path: str,
) -> str:
    """Write a derived cache with only the channels in ``subset``.

    The resulting file mirrors the original .npz layout (X, y, subj,
    baselines, modalities, fs, window_sec, stride_sec, baseline_sec,
    subjects) so it can be consumed by every model unchanged.
    """
    out = Path(out_path)
    if out.exists():
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = np.load(full_cache, allow_pickle=False)
    full_mods = list(data["modalities"])
    missing = [m for m in subset if m not in full_mods]
    if missing:
        raise ValueError(f"subset {subset} not in cache modalities {full_mods}")
    idx = [full_mods.index(m) for m in subset]
    np.savez_compressed(
        out,
        X=data["X"][:, :, idx].astype(np.float32),
        y=data["y"],
        subj=data["subj"],
        baselines=data["baselines"][:, :, idx].astype(np.float32),
        modalities=np.array(list(subset)),
        fs=int(data["fs"]),
        window_sec=float(data["window_sec"]),
        stride_sec=float(data["stride_sec"]),
        baseline_sec=float(data["baseline_sec"]),
        subjects=data["subjects"],
    )
    return str(out)


# ---------------------------------------------------------------------------
# Plain model factories (parametrised on channel count)
# ---------------------------------------------------------------------------
def _csstnet(d, nc, fs, mods):
    return CSSTNet(d=d, num_classes=nc)


def _cnn_bilstm(d, nc, fs, mods):
    return CNNBiLSTM(d=d, num_classes=nc)


def _resnet(d, nc, fs, mods):
    return ResNet1D(d=d, num_classes=nc)


PLAIN_MODELS = {
    "csstnet": _csstnet,
    "cnn_bilstm": _cnn_bilstm,
    "resnet1d": _resnet,
}

DG_METHODS = ("irm", "groupdro", "coral")


# ---------------------------------------------------------------------------
# Per-subset launcher
# ---------------------------------------------------------------------------
def run_subset(method: str, subset: Sequence[str], cache_path: str, args,
               seed: int) -> Path:
    tag = _subset_tag(subset)
    name = f"{method}_{args.task}_{tag}_s{seed}"
    print(f"\n{'=' * 72}\n  [missing-modality] {name}\n{'=' * 72}", flush=True)
    d = len(subset)
    nc = 3 if args.task == "3class" else 2

    if method == "rats":
        rcfg = RATSConfig(
            num_classes=nc, fs=args.fs,
            modalities=tuple(subset),
        )
        train_cfg = BlindLOSOConfig(
            cache_path=cache_path, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0, tta_gauges=0,
            label_smoothing=args.label_smoothing,
            early_stop_patience=args.early_stop_patience,
            inner_val_offset=args.inner_val_offset,
            max_folds=args.max_folds,
        )
        style_cache = precompute_styles_for_rats(cache_path)
        kwargs = make_rats_blind_runner(
            rcfg, cache_path,
            K_subj=args.K_subj, M_per=args.M_per,
            use_group_balanced=None,
            style_cache=style_cache,
        )
        run_loso_blind(
            name=name, cfg=train_cfg, result_dir=args.result_dir,
            resume=not args.no_resume, **kwargs,
        )
        return Path(args.result_dir) / name

    if method == "pcsstnet":
        # Use canonical PC-SSTNet defaults (cHSIC + SupCon + tail-aware +
        # uniform target sampling + EMA tracker + soft-margin Lphy) so the
        # full-modality row in this experiment matches Table~I exactly.
        pc_cfg = PCSSTNetConfig(
            d=d, num_classes=nc, fs=args.fs,
            modalities=tuple(subset),
        )
        train_cfg = BlindLOSOConfig(
            cache_path=cache_path, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0, tta_gauges=0,
            label_smoothing=args.label_smoothing,
            early_stop_patience=args.early_stop_patience,
            inner_val_offset=args.inner_val_offset,
            max_folds=args.max_folds,
        )
        style_cache = precompute_styles(cache_path)
        kwargs = make_pcsstnet_blind_runner(
            pc_cfg, cache_path,
            K_subj=args.K_subj, M_per=args.M_per,
            use_group_balanced=None,  # inferred from cfg.use_ema_sdro
            style_cache=style_cache,
        )
        run_loso_blind(
            name=name, cfg=train_cfg, result_dir=args.result_dir,
            resume=not args.no_resume, **kwargs,
        )
        return Path(args.result_dir) / name

    if method == "csstnet":
        train_cfg = BlindLOSOConfig(
            cache_path=cache_path, task=args.task, device=args.device,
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
            cache_path=cache_path, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0, tta_gauges=0,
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
            cache_path=cache_path, task=args.task, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            seed=seed,
            alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0, tta_gauges=0,
            label_smoothing=args.label_smoothing,
            early_stop_patience=args.early_stop_patience,
            inner_val_offset=args.inner_val_offset,
            max_folds=args.max_folds,
        )
        dg_cfg = DGStepConfig(
            method=method,
            irm_lambda=args.irm_lambda, irm_anneal_epochs=args.irm_anneal,
            dro_eta=args.dro_eta, coral_lambda=args.coral_lambda,
        )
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
def _parse_subsets(raw: Iterable[str]) -> List[List[str]]:
    """Accept any of the following:

        ECG          -> [['ECG']]
        ECG+EDA      -> [['ECG','EDA']]
        ECG,EDA      -> [['ECG'], ['EDA']]
    """
    subsets: List[List[str]] = []
    for tok in raw:
        for s in str(tok).split(","):
            s = s.strip()
            if not s:
                continue
            mods = [m.strip() for m in s.split("+") if m.strip()]
            if mods:
                subsets.append(mods)
    return subsets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["3class", "2class"], default="3class")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--models", nargs="+", default=["pcsstnet"])
    p.add_argument("--subsets", nargs="+", default=None,
                   help="modality subsets (e.g. ECG, EDA+Resp). "
                        "Defaults to all 7 subsets.")

    p.add_argument("--epochs", type=int, default=60,
                   help="match strict_blind_loso default for fair comparison")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--early_stop_patience", type=int, default=12)
    p.add_argument("--inner_val_offset", type=int, default=1)
    p.add_argument("--fs", type=int, default=64)
    p.add_argument("--cache", type=str, default="data/processed/wesad_cache.npz")
    p.add_argument("--cache_dir", type=str,
                   default="data/processed/missing_modality")
    p.add_argument("--device", default="cuda")
    p.add_argument("--result_dir", type=str,
                   default="results/missing_modality")
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--max_folds", type=int, default=0,
                   help="0 = full LOSO; >0 stops after N folds (smoke).")

    # CSST-v1 knobs
    p.add_argument("--alpha_csst", type=float, default=1.0)
    p.add_argument("--csst_warp", type=float, default=0.05)
    p.add_argument("--lambda_sir", type=float, default=0.1)
    p.add_argument("--dro_rho", type=float, default=5.0)
    p.add_argument("--tta_gauges", type=int, default=4)

    # PC-SSTNet knobs
    p.add_argument("--lambda_cons", type=float, default=1.0)
    p.add_argument("--lambda_adv", type=float, default=0.5)
    p.add_argument("--lambda_sdro", type=float, default=1.0)
    p.add_argument("--lambda_phy", type=float, default=0.5)
    p.add_argument("--sdro_rho", type=float, default=1.0)
    p.add_argument("--K_subj", type=int, default=8)
    p.add_argument("--M_per", type=int, default=8)
    p.add_argument("--use_ema_sdro", action="store_true")

    # DG knobs
    p.add_argument("--irm_lambda", type=float, default=1.0)
    p.add_argument("--irm_anneal", type=int, default=2)
    p.add_argument("--dro_eta", type=float, default=1.0)
    p.add_argument("--coral_lambda", type=float, default=1.0)

    args = p.parse_args()

    if args.subsets is None:
        subsets = DEFAULT_SUBSETS
    else:
        subsets = _parse_subsets(args.subsets)
    print(f"[missing-modality] running subsets: "
          f"{[_subset_tag(s) for s in subsets]}", flush=True)

    summary_index: List[dict] = []
    for subset in subsets:
        tag = _subset_tag(subset)
        cache = _materialize_subset_cache(
            args.cache, subset,
            os.path.join(args.cache_dir, f"wesad_{tag}.npz"),
        )
        for seed in args.seeds:
            for m in args.models:
                run_dir = run_subset(m, subset, cache, args, seed)
                fpath = run_dir / "summary.json"
                if fpath.exists():
                    with open(fpath, "r") as fh:
                        s = json.load(fh)
                    summary_index.append({
                        "subset": tag,
                        "method": m,
                        "seed": seed,
                        "acc_mean": s.get("acc", {}).get("mean"),
                        "f1_macro_mean": s.get("f1_macro", {}).get("mean"),
                        "worst_acc": s.get("worst_subject_acc"),
                        "worst_f1": s.get("worst_subject_f1"),
                        "summary_path": str(fpath),
                    })

    out_idx = Path(args.result_dir) / "missing_modality_index.json"
    out_idx.parent.mkdir(parents=True, exist_ok=True)
    with open(out_idx, "w") as fh:
        json.dump(summary_index, fh, indent=2)
    print(f"\n[missing-modality] wrote index -> {out_idx}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
