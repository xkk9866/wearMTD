"""
Launch double-out cross-fit teachers (PCSSTNET, LPTR-light) on a chosen
panel of outer folds.

Usage:
    python experiments/train_doubleout_teachers.py \
        --teacher pcsstnet --task 3class --seed 0 \
        --outer 0 1 2 3 4 5 6 7 9 \
        --K 3 --epochs 30 --device cuda:0

For each outer fold ``s_star`` and each inner group ``g_k`` (deterministic
sorted partition of the outer pool ``S \ {s*, sv}`` into K groups), this
trains one teacher on ``outer_pool \ g_k`` with sv as inner-val and writes
per-subject predictions for every ``s in g_k`` to::

    results/doubleout/{teacher_name}_{task}_outer{s_star:02d}_s{seed}/fold_{s:02d}.npy

The output directory then contains one ``fold_{s:02d}.npy`` for every
``s in S \ {s*, sv}``, exactly mirroring the layout assumed by
``_load_subject_teacher_probs`` but with double-out provenance.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.method.pcsst_runner import (
    make_pcsstnet_blind_runner,
    precompute_styles,
)
from src.method.pcsstnet import PCSSTNetConfig
from src.training.blind_loso import BlindLOSOConfig
from src.training.doubleout import (
    doubleout_fold_split,
    train_doubleout_teacher_one,
)


def build_pcsstnet_kwargs(
    teacher: str, task: str, args, cache_path: str, style_cache,
):
    """Build the model_fn / setup_fold_fn / train_step_fn for one teacher.

    ``teacher`` is one of {"pcsstnet", "pcsst_lptr_light"}.
    """
    is_lptr = teacher == "pcsst_lptr_light"
    pc_cfg = PCSSTNetConfig(
        d=3, num_classes=3 if task == "3class" else 2,
        fs=args.fs,
        modalities=("ECG", "EDA", "Resp"),
        lambda_cons=args.lambda_cons, lambda_adv=args.lambda_adv,
        lambda_sdro=args.lambda_sdro, lambda_phy=args.lambda_phy,
        lambda_hsic=args.lambda_hsic,
        lambda_supcon=args.lambda_supcon,
        lambda_transport_cls=(0.1 if is_lptr else 0.0),
        sdro_rho=args.sdro_rho,
        cvar_alpha=args.cvar_alpha,
        tail_lambda_var=args.tail_lambda_var,
        tail_tau=args.tail_tau,
        phy_margin=args.phy_margin,
        hard_eta_dist=args.hard_eta_dist,
        hard_beta_loss=args.hard_beta_loss,
        supcon_temperature=args.supcon_temperature,
        use_film=not args.no_film,
        hard_transport=False,
        use_tail_aware=not args.no_tail_aware,
        use_chsic=not args.no_chsic,
        use_supcon=not args.no_supcon,
        enable_pc_sst=not args.disable_pc_sst,
        enable_disentangle=not args.disable_disentangle,
        enable_phy=not args.disable_phy,
        enable_sdro=not args.disable_sdro,
    )
    return make_pcsstnet_blind_runner(
        pc_cfg, cache_path,
        K_subj=args.K_subj, M_per=args.M_per,
        use_group_balanced=None,
        style_cache=style_cache,
    )


def main() -> int:
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--teacher", choices=["pcsstnet", "pcsst_lptr_light"],
                   required=True)
    p.add_argument("--task", choices=["3class", "2class"], default="3class")
    p.add_argument("--cache", default="data/processed/wesad_cache.npz")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--outer", type=int, nargs="+", required=True,
                   help="outer test subjects (each gets its own teacher set)")
    p.add_argument("--K", type=int, default=3,
                   help="inner-fold count for cross-fit")
    p.add_argument("--inner_val_offset", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30,
                   help="teacher epochs (kept moderate to bound compute)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--early_stop_patience", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fs", type=int, default=64)
    p.add_argument("--result_root", default="results/doubleout")
    p.add_argument("--K_subj", type=int, default=8)
    p.add_argument("--M_per", type=int, default=8)
    # PC-SSTNet defaults (mirror strict_blind_loso.py).
    p.add_argument("--lambda_cons", type=float, default=0.1)
    p.add_argument("--lambda_adv", type=float, default=0.1)
    p.add_argument("--lambda_sdro", type=float, default=0.1)
    p.add_argument("--lambda_phy", type=float, default=0.1)
    p.add_argument("--lambda_hsic", type=float, default=0.05)
    p.add_argument("--lambda_supcon", type=float, default=0.05)
    p.add_argument("--sdro_rho", type=float, default=0.1)
    p.add_argument("--cvar_alpha", type=float, default=0.4)
    p.add_argument("--tail_lambda_var", type=float, default=0.05)
    p.add_argument("--tail_tau", type=float, default=0.7)
    p.add_argument("--phy_margin", type=float, default=0.1)
    p.add_argument("--hard_eta_dist", type=float, default=0.0)
    p.add_argument("--hard_beta_loss", type=float, default=0.0)
    p.add_argument("--supcon_temperature", type=float, default=0.2)
    p.add_argument("--no_film", action="store_true")
    p.add_argument("--no_tail_aware", action="store_true")
    p.add_argument("--no_chsic", action="store_true")
    p.add_argument("--no_supcon", action="store_true")
    p.add_argument("--disable_pc_sst", action="store_true")
    p.add_argument("--disable_disentangle", action="store_true")
    p.add_argument("--disable_phy", action="store_true")
    p.add_argument("--disable_sdro", action="store_true")
    args = p.parse_args()

    out_root = Path(args.result_root)
    out_root.mkdir(parents=True, exist_ok=True)
    audit_log_path = out_root / (
        f"audit_{args.teacher}_{args.task}_s{args.seed}.json")
    audit_log = []

    style_cache = precompute_styles(args.cache)
    n_subjects = 15

    for s_star in args.outer:
        split = doubleout_fold_split(
            s_star, n_subjects=n_subjects, K=args.K,
            inner_val_offset=args.inner_val_offset,
        )
        sv = split["val_subj"]
        groups = split["inner_groups"]
        out_dir = out_root / (
            f"{args.teacher}_{args.task}_outer{s_star:02d}_s{args.seed}")
        for k, g_k in enumerate(groups):
            train_pool = sorted(
                set(split["outer_pool"]) - set(g_k))
            tag = f"outer={s_star} inner={k} train={train_pool} infer={g_k}"
            print(f"[doubleout] {args.teacher} | {tag}", flush=True)
            t0 = time.time()
            cfg = BlindLOSOConfig(
                cache_path=args.cache, task=args.task,
                device=args.device,
                epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, seed=args.seed,
                early_stop_patience=args.early_stop_patience,
                inner_val_offset=args.inner_val_offset,
                temperature_scaling=True,
            )
            kwargs = build_pcsstnet_kwargs(
                args.teacher, args.task, args, args.cache, style_cache)
            try:
                train_doubleout_teacher_one(
                    cfg,
                    train_subjects=train_pool,
                    val_subj=sv,
                    infer_subjects=g_k,
                    out_dir=out_dir,
                    outer_test_subj=s_star,
                    leakage_audit_log=audit_log,
                    **kwargs,
                )
            except Exception as e:
                import traceback
                print(f"[doubleout] FAILED {tag}: {e}", flush=True)
                traceback.print_exc()
                continue
            dt = time.time() - t0
            print(f"[doubleout] DONE outer={s_star} inner={k} "
                  f"saved={g_k} dt={dt:.1f}s", flush=True)

    audit_log_path.write_text(
        json.dumps(audit_log, indent=2), encoding="utf-8")
    print(f"[doubleout] audit -> {audit_log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
