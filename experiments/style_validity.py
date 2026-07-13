"""
Style-transport validity experiment.

After training a PC-SSTNet, we sample windows from each subject, transport
them to every *other* training subject's style, and compare physiological
properties of ``x`` vs ``T(x)``.  Healthy PC-SST should:

    * shift the channel mean / std towards the target subject;
    * preserve the protected-band PSD shape;
    * keep HRV RMSSD and respiration rate within physiologically plausible
      ranges (drift bounded by within-subject variation);
    * land transported windows near the *target* subject in style space.

We also export a 2-D projection (UMAP / t-SNE / PCA) of the style
embeddings ``e_s`` for the source subjects vs ``e_q`` for the targets,
overlaid with affect-label colours, so the paper can include the
qualitative figure that kills the "you might just be breaking the signal"
critique.

Usage
-----
    python experiments/style_validity.py --task 3class --n_per_subject 32
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.wesad import WESADDataset
from src.method.pcsstnet import PCSSTNetConfig
from src.method.pcsst_runner import (
    make_pcsstnet_blind_runner,
    precompute_styles,
)
from src.training.blind_loso import (
    BlindLOSOConfig,
    _train_fold_blind,
    select_inner_val_subject,
)
from src.utils.seed import set_seed
from src.utils.style_validity import (
    project_2d,
    summarise_validity,
)


def _train_pcsstnet(args, fold_subj, style_cache):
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
    cfg = BlindLOSOConfig(
        cache_path=args.cache, task=args.task, device=args.device,
        epochs=args.probe_epochs, batch_size=args.batch_size, lr=args.lr,
        seed=args.seed, label_smoothing=0.0,
        early_stop_patience=int(getattr(args, "early_stop_patience", 8) or 8),
        alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0,
        tta_gauges=0, temperature_scaling=False,
        inner_val_offset=args.inner_val_offset,
    )
    set_seed(args.seed)
    pc_cfg = PCSSTNetConfig(
        d=d, num_classes=nc, fs=fs, modalities=tuple(modalities),
    )
    kwargs = make_pcsstnet_blind_runner(
        pc_cfg, args.cache, K_subj=8, M_per=8, use_group_balanced=True,
        style_cache=style_cache,
    )
    fold_info = {
        "test_subj": fold_subj, "val_subj": val_subj,
        "train_subj_ids": train_subj_ids, "train_subj_list": train_subj,
        "all_baselines": all_baselines, "modalities": modalities, "fs": fs,
        "n_train_subjects": len(train_subj), "num_classes": nc, "d": d,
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
    return model, train_ds, train_subj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["3class", "2class"], default="3class")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold_subj", type=int, default=0)
    p.add_argument("--probe_epochs", type=int, default=20)
    p.add_argument("--early_stop_patience", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--n_per_subject", type=int, default=32)
    p.add_argument("--inner_val_offset", type=int, default=1)
    p.add_argument("--cache", type=str, default="data/processed/wesad_cache.npz")
    p.add_argument("--device", default="cuda")
    p.add_argument("--result_dir", type=str,
                   default="results/analysis/style_validity")
    p.add_argument("--projection", choices=["umap", "tsne", "pca"],
                   default="umap")
    args = p.parse_args()

    out_dir = Path(args.result_dir); out_dir.mkdir(parents=True, exist_ok=True)
    style_cache = precompute_styles(args.cache)
    print(f"[style-validity] training PC-SSTNet on fold {args.fold_subj}",
          flush=True)
    model, train_ds, train_subj = _train_pcsstnet(
        args, args.fold_subj, style_cache)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    # ------------------------------------------------------------------
    # Sample n_per_subject windows from every train subject
    # ------------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    chosen_idx = []
    for s in train_subj:
        m = np.where(train_ds.subj == s)[0]
        if len(m) == 0:
            continue
        sel = rng.choice(m, size=min(args.n_per_subject, len(m)),
                         replace=False)
        chosen_idx.extend([int(i) for i in sel])
    chosen_idx = np.array(chosen_idx)

    xs, ys, subjs = [], [], []
    for i in chosen_idx:
        x, _b, y, sj = train_ds[i]
        xs.append(x); ys.append(int(y)); subjs.append(int(sj))
    xs = torch.stack(xs).to(device)
    subj_t = torch.tensor(subjs, dtype=torch.long).to(device)
    ys_arr = np.asarray(ys); subjs_arr = np.asarray(subjs)

    print(f"[style-validity] sampling {len(xs)} windows from {len(train_subj)} "
          f"subjects, applying PC-SST...", flush=True)
    with torch.no_grad():
        x_t, info = model.transport(xs, subj_t,
                                     use_film=True, time_warp=False)

    # ------------------------------------------------------------------
    # Physiological preservation summary
    # ------------------------------------------------------------------
    fs = int(model.cfg.fs)
    modalities = list(model.cfg.modalities)
    summary = summarise_validity(
        xs.detach().cpu().numpy(), x_t.detach().cpu().numpy(),
        modalities, fs,
    )
    psd_path = out_dir / "physio_summary.json"
    psd_path.write_text(json.dumps({
        "psd": summary.psd, "eda": summary.eda,
        "hrv": summary.hrv, "resp": summary.resp,
        "n_windows": int(len(xs)), "modalities": modalities,
    }, indent=2))
    print(f"[style-validity] -> {psd_path}", flush=True)

    # ------------------------------------------------------------------
    # 2-D style-embedding projection
    # ------------------------------------------------------------------
    e_s = info.e_s.detach().cpu().numpy()
    e_q = info.e_q.detach().cpu().numpy()
    target = info.target_subj.detach().cpu().numpy()
    z2_s = project_2d(e_s, method=args.projection, seed=args.seed)
    z2_q = project_2d(e_q, method=args.projection, seed=args.seed)

    npz_path = out_dir / "style_projection.npz"
    np.savez(npz_path,
             e_s=e_s, e_q=e_q,
             z2_s=z2_s.astype(np.float32),
             z2_q=z2_q.astype(np.float32),
             source_subj=subjs_arr.astype(np.int32),
             target_subj=target.astype(np.int32),
             affect_label=ys_arr.astype(np.int32),
             projection=args.projection)
    print(f"[style-validity] -> {npz_path}", flush=True)

    # ------------------------------------------------------------------
    # Optional matplotlib figure
    # ------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        for ax, z2, sids, title in [
            (axes[0], z2_s, subjs_arr, "source style e_s"),
            (axes[1], z2_q, target, "target style e_q"),
        ]:
            for s in np.unique(sids):
                m = sids == s
                ax.scatter(z2[m, 0], z2[m, 1], s=14, alpha=0.7,
                            label=f"S{int(s)}")
            ax.set_title(title)
            ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig_path = out_dir / "style_projection.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"[style-validity] -> {fig_path}", flush=True)
    except Exception as e:
        print(f"[style-validity] (matplotlib not available: {e})", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
