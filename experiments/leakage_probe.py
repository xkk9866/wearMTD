"""
Leakage-probe experiment.

For every method (PC-SSTNet, CSST-Net v1, CNN-BiLSTM, ResNet1D), train a
model under the strict blind protocol on ONE outer fold (the default is
``test_subj=0``), then freeze it and fit a logistic-regression subject
classifier on the penultimate features of the *training* subjects.  Lower
subject-id accuracy ⇒ less identity leakage in ``h_c``.

Output
------
``{result_dir}/leakage_table.json`` -- per-method dict with chance baseline,
test acc, balanced acc, F1, and the train-set accuracy (overfitting check).

Usage
-----
    python experiments/leakage_probe.py --task 3class --models pcsstnet csstnet cnn_bilstm resnet1d
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baselines.cnn_bilstm import CNNBiLSTM
from src.baselines.resnet1d import ResNet1D
from src.datasets.wesad import WESADDataset
from src.method.model import CSSTNet
from src.method.pcsstnet import PCSSTNetConfig
from src.method.pcsst_runner import (
    make_pcsstnet_blind_runner,
    precompute_styles,
)
from src.training.blind_loso import (
    BlindLOSOConfig,
    _train_fold_blind,
    default_train_step,
    select_inner_val_subject,
)
from src.utils.leakage_probe import (
    extract_features,
    run_leakage_probe,
    subject_classification_score,
)
from src.utils.seed import set_seed


def _build_train_cfg(args, seed):
    return BlindLOSOConfig(
        cache_path=args.cache, task=args.task, device=args.device,
        epochs=args.probe_epochs, batch_size=args.batch_size, lr=args.lr,
        seed=seed,
        alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0, tta_gauges=0,
        label_smoothing=args.label_smoothing,
        early_stop_patience=args.early_stop_patience,
        inner_val_offset=args.inner_val_offset,
        temperature_scaling=False,
    )


def _train_one(model_kind: str, args, seed: int, fold_subj: int,
               style_cache):
    """Train one model under blind protocol on a single outer fold and
    return the trained model + train_loader (for feature extraction)."""
    meta = np.load(args.cache, allow_pickle=False)
    n_subj = int(meta["baselines"].shape[0])
    fs = int(meta["fs"])
    modalities = list(meta["modalities"])
    nc = 3 if args.task == "3class" else 2
    d = int(meta["X"].shape[-1])
    all_baselines = torch.from_numpy(meta["baselines"]).float()

    val_subj = select_inner_val_subject(fold_subj, list(range(n_subj)),
                                         offset=args.inner_val_offset)
    train_subj = [s for s in range(n_subj) if s not in (fold_subj, val_subj)]
    train_subj_ids = torch.tensor(train_subj, dtype=torch.long)
    train_ds = WESADDataset(args.cache, train_subj, task=args.task)
    val_ds = WESADDataset(args.cache, [val_subj], task=args.task)
    test_ds = WESADDataset(args.cache, [fold_subj], task=args.task)

    cfg = _build_train_cfg(args, seed)
    set_seed(seed)

    if model_kind == "pcsstnet":
        pc_cfg = PCSSTNetConfig(
            d=d, num_classes=nc, fs=fs,
            modalities=tuple(modalities),
        )
        kwargs = make_pcsstnet_blind_runner(
            pc_cfg, args.cache, K_subj=8, M_per=8, use_group_balanced=True,
            style_cache=style_cache,
        )
        fold_info = {
            "test_subj": fold_subj, "val_subj": val_subj,
            "train_subj_ids": train_subj_ids, "train_subj_list": train_subj,
            "all_baselines": all_baselines, "modalities": modalities,
            "fs": fs, "n_train_subjects": len(train_subj),
            "num_classes": nc, "d": d,
            "cache_path": args.cache, "task": args.task,
        }
        model = kwargs["model_fn"](d, nc, fs, modalities, fold_info)
        kwargs["setup_fold_fn"](model, fold_info)
        ctx_extra = (kwargs["extra_ctx_fn"](fold_info)
                     if kwargs.get("extra_ctx_fn") else None)
        _, _ = _train_fold_blind(
            model, train_ds, val_ds, test_ds, cfg,
            all_baselines=all_baselines, train_subj_ids=train_subj_ids,
            train_step_fn=kwargs["train_step_fn"],
            train_loader_fn=kwargs["train_loader_fn"],
            fold_ctx_extra=ctx_extra,
        )
        return model, train_ds

    if model_kind in ("pcsstnet_marginal_hsic", "pcsstnet_no_disent"):
        # Two diagnostic variants of PC-SSTNet for the leakage probe.
        # ``pcsstnet_marginal_hsic`` uses the unconditional HSIC instead
        # of the class-conditional one, no SupCon.  ``pcsstnet_no_disent``
        # turns off cHSIC, SupCon and consistency, so the probe answers
        # ``what does subject leakage look like with no disentanglement
        # pressure at all?''
        pc_cfg = PCSSTNetConfig(
            d=d, num_classes=nc, fs=fs, modalities=tuple(modalities),
        )
        if model_kind == "pcsstnet_marginal_hsic":
            pc_cfg.use_chsic = False
            pc_cfg.use_hsic = True
            pc_cfg.use_supcon = False
        else:  # pcsstnet_no_disent
            pc_cfg.enable_disentangle = False
        kwargs = make_pcsstnet_blind_runner(
            pc_cfg, args.cache,
            K_subj=8, M_per=8, use_group_balanced=None,
            style_cache=style_cache,
        )
        fold_info = {
            "test_subj": fold_subj, "val_subj": val_subj,
            "train_subj_ids": train_subj_ids, "train_subj_list": train_subj,
            "all_baselines": all_baselines, "modalities": modalities,
            "fs": fs, "n_train_subjects": len(train_subj),
            "num_classes": nc, "d": d,
            "cache_path": args.cache, "task": args.task,
        }
        model = kwargs["model_fn"](d, nc, fs, modalities, fold_info)
        kwargs["setup_fold_fn"](model, fold_info)
        ctx_extra = (kwargs["extra_ctx_fn"](fold_info)
                     if kwargs.get("extra_ctx_fn") else None)
        _, _ = _train_fold_blind(
            model, train_ds, val_ds, test_ds, cfg,
            all_baselines=all_baselines, train_subj_ids=train_subj_ids,
            train_step_fn=kwargs["train_step_fn"],
            train_loader_fn=kwargs["train_loader_fn"],
            fold_ctx_extra=ctx_extra,
        )
        return model, train_ds

    if model_kind == "csstnet":
        cfg.alpha_csst = 1.0; cfg.csst_warp = 0.05
        cfg.lambda_sir = 0.1; cfg.dro_rho = 5.0
        model = CSSTNet(d=d, num_classes=nc)
        _, _ = _train_fold_blind(
            model, train_ds, val_ds, test_ds, cfg,
            all_baselines=all_baselines, train_subj_ids=train_subj_ids,
            train_step_fn=default_train_step,
        )
        return model, train_ds

    if model_kind == "cnn_bilstm":
        model = CNNBiLSTM(d=d, num_classes=nc)
    elif model_kind == "resnet1d":
        model = ResNet1D(d=d, num_classes=nc)
    elif model_kind == "csstnet_plain":
        model = CSSTNet(d=d, num_classes=nc)
    else:
        raise ValueError(f"unknown model: {model_kind}")
    _, _ = _train_fold_blind(
        model, train_ds, val_ds, test_ds, cfg,
        all_baselines=all_baselines, train_subj_ids=train_subj_ids,
        train_step_fn=default_train_step,
    )
    return model, train_ds


def _resnet_features(model, x):
    """ResNet1D: features = global-avg-pooled conv features (last block)."""
    y = x.transpose(1, 2)
    y = model.stem(y)
    y = model.stages(y)
    y = y.mean(dim=-1)
    y = model.norm(y)
    return y


def _cnnbilstm_features(model, x):
    """CNNBiLSTM: features = mean-pooled BiLSTM hidden states (pre-head)."""
    y = x.transpose(1, 2)
    y = model.convs(y).transpose(1, 2)
    out, _ = model.lstm(y)
    return out.mean(dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["3class", "2class"], default="3class")
    p.add_argument("--models", nargs="+", default=[
        "pcsstnet", "csstnet", "csstnet_plain", "cnn_bilstm", "resnet1d",
    ])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--fold_subj", type=int, default=0,
                   help="outer test subject for the probe (other subjects are train)")
    p.add_argument("--probe_epochs", type=int, default=20,
                   help="training epochs for the probe model (cheap)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--early_stop_patience", type=int, default=8)
    p.add_argument("--inner_val_offset", type=int, default=1)
    p.add_argument("--classifier", choices=["lr", "mlp"], default="lr")
    p.add_argument("--cache", type=str, default="data/processed/wesad_cache.npz")
    p.add_argument("--device", default="cuda")
    p.add_argument("--result_dir", type=str, default="results/analysis/leakage")
    args = p.parse_args()

    out_dir = Path(args.result_dir); out_dir.mkdir(parents=True, exist_ok=True)
    style_cache = precompute_styles(args.cache)
    table = {}

    for model_kind in args.models:
        per_seed = []
        for seed in args.seeds:
            print(f"\n[leakage-probe] training {model_kind}  seed={seed}",
                  flush=True)
            model, train_ds = _train_one(
                model_kind, args, seed, args.fold_subj, style_cache)
            device = torch.device(args.device if torch.cuda.is_available()
                                  else "cpu")
            model.to(device).eval()
            loader = DataLoader(train_ds, batch_size=args.batch_size,
                                shuffle=False, num_workers=0)
            feature_fn = None
            if model_kind == "resnet1d":
                feature_fn = _resnet_features
            elif model_kind == "cnn_bilstm":
                feature_fn = _cnnbilstm_features
            row_full = run_leakage_probe(
                model, loader, device,
                classifier=args.classifier, seed=seed,
                feature_fn=feature_fn,
            )
            row = row_full | {"seed": seed}
            cc = row.get("cc_mean_test_acc")
            print(f"  -> marg_test_acc={row['test_acc']:.4f} "
                  f"cc_mean_test_acc={cc if cc is None else f'{cc:.4f}'} "
                  f"chance={row['chance']:.4f} "
                  f"leakage_above_chance={row['leakage_above_chance']:.4f}",
                  flush=True)
            per_seed.append(row)
        cc_means = [r.get("cc_mean_test_acc") for r in per_seed
                    if r.get("cc_mean_test_acc") is not None]
        table[model_kind] = {
            "per_seed": per_seed,
            "mean_test_acc": float(np.mean([r["test_acc"] for r in per_seed])),
            "mean_balanced_acc": float(np.mean(
                [r["test_balanced_acc"] for r in per_seed])),
            "mean_macro_f1": float(np.mean(
                [r["test_macro_f1"] for r in per_seed])),
            "mean_cc_test_acc": (float(np.mean(cc_means))
                                  if cc_means else None),
            "mean_leakage_above_chance": float(np.mean(
                [r["leakage_above_chance"] for r in per_seed])),
        }

    out = out_dir / "leakage_table.json"
    out.write_text(json.dumps(table, indent=2))
    print(f"\n[leakage-probe] wrote {out}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
