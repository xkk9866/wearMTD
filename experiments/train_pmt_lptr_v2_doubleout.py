"""
Strict-blind nested LOSO student under double-out teacher construction.

This is a thin shim around the existing PMT-LPTR-v2 trainer that overrides
``_load_subject_teacher_probs`` so that, for outer fold ``s*``, the per-train
subject teacher probabilities come from the per-fold doubleout artefacts
``results/doubleout/{teacher}_{task}_outer{s*:02d}_s{seed}/fold_{s:02d}.npy``
instead of the single-out ``results/blind/.../fold_{s:02d}.npy``.

The student model, hyper-parameters, training schedule, optimisation, and
final inference protocol are otherwise identical to the existing strict-blind
runner.  The only protocol difference is the *origin* of the soft labels.

Supported student methods:
    pcsstnet
    pcsst_lptr_light
    pcsst_pmt_pc_kd       (single mean-teacher KD)
    pcsst_pmt_lp_kd       (single tail-teacher KD)
    pcsst_pmt_equal_kd    (uniform two-teacher KD)
    pcsst_pmt_dkd         (decoupled KD on the Pareto teacher)
    pcsst_pmt_student     (PMT baseline)
    pcsst_pmt_adaptive    (entropy/disagreement adaptive two-teacher KD)
    pcsst_pmt_tailkd      (PMT + Module A)
    pcsst_pmt_cbce        (PMT + Module B)
    pcsst_pmt_meankd      (PMT + Module D)
    pcsst_pmt_v2          (PMT-LPTR-V2 with A/B/D)
    pcsst_pmt_v2_adaptive (PMT-LPTR-V2 with adaptive Pareto alpha)
    pcsst_pmt_v3          (PMT-LPTR-V3 with V2 modules plus V3 gates)

For ``pcsstnet`` and ``pcsst_lptr_light`` the student does not consume
soft labels, so the double-out variant only re-runs the model under the same
strict-blind protocol with ``inner_val_offset`` matched to the teachers.
We still write artefacts under ``results/doubleout_blind/{name}/fold_*.npy``
to keep the analysis pipeline cleanly separated from the single-out blind
results.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.strict_blind_loso as sbl
from src.method.pcsst_runner import (
    make_pcsstnet_blind_runner,
    precompute_styles,
)
from src.method.pcsstnet import PCSSTNetConfig
from src.training.blind_loso import BlindLOSOConfig, run_loso_blind


# ---------------------------------------------------------------------------
# Per-outer-fold teacher loader: replaces _load_subject_teacher_probs.
# ---------------------------------------------------------------------------
def make_doubleout_teacher_loader(task: str, seed: int, outer_test_subj: int,
                                  doubleout_root: Path):
    pc_dir = doubleout_root / (
        f"pcsstnet_{task}_outer{outer_test_subj:02d}_s{seed}")
    lp_dir = doubleout_root / (
        f"pcsst_lptr_light_{task}_outer{outer_test_subj:02d}_s{seed}")

    def loader(subject: int, _seed: int) -> Tuple[np.ndarray, np.ndarray]:
        pc = pc_dir / f"fold_{int(subject):02d}.npy"
        lp = lp_dir / f"fold_{int(subject):02d}.npy"
        if not pc.exists() or not lp.exists():
            raise FileNotFoundError(
                f"missing double-out teacher artefact: pc={pc} lp={lp}"
            )
        d_pc = np.load(pc, allow_pickle=True).item()
        d_lp = np.load(lp, allow_pickle=True).item()
        if not np.array_equal(d_pc["y_true"], d_lp["y_true"]):
            raise RuntimeError(
                f"teacher fold mismatch for subject {subject}")
        return (d_pc["y_prob"].astype(np.float32),
                d_lp["y_prob"].astype(np.float32))

    return loader


def make_doubleout_train_loader_fn(task: str, seed: int,
                                   outer_test_subj: int,
                                   doubleout_root: Path,
                                   batch_size: int):
    """Replacement for ``_pmt_train_loader_fn`` that uses the double-out
    teacher artefacts."""

    def _loader_fn(train_ds, train_cfg, ctx_extra):
        teacher_load = make_doubleout_teacher_loader(
            task=task, seed=seed,
            outer_test_subj=outer_test_subj,
            doubleout_root=doubleout_root,
        )
        per_subject = {
            int(s): teacher_load(int(s), int(train_cfg.seed))
            for s in sorted(set(int(v) for v in train_ds.subj.tolist()))
        }
        counters = {s: 0 for s in per_subject}
        pc_out, lp_out = [], []
        for s_raw in train_ds.subj:
            s = int(s_raw)
            i = counters[s]
            pc_out.append(per_subject[s][0][i])
            lp_out.append(per_subject[s][1][i])
            counters[s] += 1
        pc_arr = np.asarray(pc_out, dtype=np.float32)
        lp_arr = np.asarray(lp_out, dtype=np.float32)
        wrapped = sbl._TeacherProbDataset(train_ds, pc_arr, lp_arr)
        return DataLoader(
            wrapped, batch_size=batch_size, shuffle=True,
            num_workers=0, pin_memory=True,
        )

    return _loader_fn


# ---------------------------------------------------------------------------
# Per-fold runner: trains one outer fold under the double-out teachers.
# ---------------------------------------------------------------------------
def run_doubleout_fold(method: str, args, seed: int, outer_test_subj: int,
                       style_cache):
    name = f"{method}_{args.task}_s{seed}"
    out_dir = Path(args.result_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_path = out_dir / f"fold_{outer_test_subj:02d}.npy"
    if not args.no_resume and fold_path.exists():
        print(f"[doubleout-student] {name} fold {outer_test_subj} cached.")
        return

    pmt_methods = {
        "pcsst_pmt_pc_kd",
        "pcsst_pmt_lp_kd",
        "pcsst_pmt_equal_kd",
        "pcsst_pmt_dkd",
        "pcsst_pmt_student",
        "pcsst_pmt_adaptive",
        "pcsst_pmt_tailkd",
        "pcsst_pmt_cbce",
        "pcsst_pmt_meankd",
        "pcsst_pmt_v2",
        "pcsst_pmt_v2_adaptive",
        "pcsst_pmt_v3",
    }
    is_pmt = method in pmt_methods
    is_lptr = method in {"pcsst_lptr_light"} | pmt_methods
    lptr_weight = (0.1 if method in {"pcsst_lptr_light"} | pmt_methods
                   else args.lambda_transport_cls)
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
        "pcsst_pmt_v3",
    }
    is_v3 = method == "pcsst_pmt_v3"
    pmt_alpha = float(args.pmt_alpha)
    if method == "pcsst_pmt_pc_kd":
        pmt_alpha = 0.0
    elif method == "pcsst_pmt_lp_kd":
        pmt_alpha = 1.0
    elif method == "pcsst_pmt_equal_kd":
        pmt_alpha = 0.5

    pc_cfg = PCSSTNetConfig(
        d=3, num_classes=3 if args.task == "3class" else 2,
        fs=args.fs, modalities=("ECG", "EDA", "Resp"),
        lambda_cons=args.lambda_cons, lambda_adv=args.lambda_adv,
        lambda_sdro=args.lambda_sdro, lambda_phy=args.lambda_phy,
        lambda_hsic=args.lambda_hsic,
        lambda_supcon=args.lambda_supcon,
        lambda_transport_cls=(lptr_weight if is_lptr else 0.0),
        lambda_pmt_kd=(
            args.lambda_pmt_kd
            if is_pmt and method != "pcsst_pmt_dkd" else 0.0
        ),
        lambda_pmt_dkd=(
            args.lambda_pmt_dkd
            if method == "pcsst_pmt_dkd" else 0.0
        ),
        pmt_dkd_alpha=args.pmt_dkd_alpha,
        pmt_dkd_beta=args.pmt_dkd_beta,
        lambda_cbce_trans=cbce_w,
        lambda_tail_kd=tail_kd_w,
        tail_kd_soft_mask=True,
        tail_kd_a=args.tail_kd_a,
        tail_kd_b=args.tail_kd_b,
        lambda_mean_kd=mean_kd_w,
        mean_kd_entropy_tau=args.mean_kd_entropy_tau,
        pmt_kd_temperature=args.pmt_kd_temperature,
        cbce_focal_gamma=(float(args.cbce_focal_gamma)
                          if is_v3 else 0.0),
        tail_kd_margin=(float(args.tail_kd_margin)
                        if is_v3 else 0.0),
        mean_kd_gate_sharpness=(float(args.mean_kd_gate_sharpness)
                               if is_v3 else 0.0),
        kd_confidence_gate=(bool(args.kd_confidence_gate)
                           if is_v3 else False),
        pmt_adaptive_alpha=adaptive_alpha,
        pmt_alpha_base=pmt_alpha,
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
    train_cfg = BlindLOSOConfig(
        cache_path=args.cache, task=args.task, device=args.device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        seed=seed,
        alpha_csst=0.0, lambda_sir=0.0, dro_rho=0.0,
        tta_gauges=args.pcsst_tta_gauges,
        label_smoothing=args.label_smoothing,
        early_stop_patience=args.early_stop_patience,
        inner_val_offset=args.inner_val_offset,
        max_folds=0,
    )
    kwargs = make_pcsstnet_blind_runner(
        pc_cfg, args.cache,
        K_subj=args.K_subj, M_per=args.M_per,
        use_group_balanced=None,
        style_cache=style_cache,
    )
    if is_pmt:
        kwargs["train_loader_fn"] = make_doubleout_train_loader_fn(
            task=args.task, seed=seed,
            outer_test_subj=outer_test_subj,
            doubleout_root=Path(args.doubleout_root),
            batch_size=args.batch_size,
        )

    _run_one_outer_fold(
        method=method, name=name, cfg=train_cfg,
        result_dir=args.result_root,
        target_outer_subj=outer_test_subj,
        kwargs=kwargs,
    )


def _run_one_outer_fold(*, method, name, cfg, result_dir,
                        target_outer_subj, kwargs):
    """Train + evaluate a single outer fold under the strict protocol.

    Mirrors the per-fold logic inside ``run_loso_blind`` exactly, but for
    just one outer test subject so that double-out runs can interleave folds
    across processes without any placeholder hacks.
    """
    from src.training.blind_loso import (
        FoldResult, _train_fold_blind, select_inner_val_subject, set_seed,
    )

    set_seed(int(cfg.seed))
    out_root = Path(result_dir) / name
    out_root.mkdir(parents=True, exist_ok=True)
    fold_path = out_root / f"fold_{int(target_outer_subj):02d}.npy"
    if fold_path.exists():
        print(f"[doubleout-student] {name} fold {target_outer_subj} cached.",
              flush=True)
        return

    meta = np.load(cfg.cache_path, allow_pickle=False)
    n_subjects = int(meta["baselines"].shape[0])
    fs = int(meta["fs"])
    modalities = list(meta["modalities"])
    d = int(meta["X"].shape[-1])
    num_classes = 3 if cfg.task == "3class" else 2
    all_baselines = torch.from_numpy(meta["baselines"]).float()
    all_subjects = list(range(n_subjects))

    test_subj = int(target_outer_subj)
    val_subj = select_inner_val_subject(test_subj, all_subjects,
                                        offset=cfg.inner_val_offset)
    train_subj = [j for j in all_subjects if j not in (test_subj, val_subj)]
    train_subj_ids = torch.tensor(train_subj, dtype=torch.long)

    from src.datasets.wesad import WESADDataset
    train_ds = WESADDataset(cfg.cache_path, train_subj, task=cfg.task)
    val_ds = WESADDataset(cfg.cache_path, [val_subj], task=cfg.task)
    test_ds = WESADDataset(cfg.cache_path, [test_subj], task=cfg.task)

    fold_info = {
        "test_subj": test_subj, "val_subj": val_subj,
        "train_subj_ids": train_subj_ids,
        "train_subj_list": train_subj,
        "all_baselines": all_baselines,
        "modalities": modalities, "fs": fs,
        "n_train_subjects": len(train_subj),
        "num_classes": num_classes, "d": d,
        "cache_path": cfg.cache_path, "task": cfg.task,
    }
    if kwargs.get("pass_fold_info_to_model", False):
        model = kwargs["model_fn"](d, num_classes, fs, modalities, fold_info)
    else:
        model = kwargs["model_fn"](d, num_classes, fs, modalities)
    if kwargs.get("setup_fold_fn") is not None:
        kwargs["setup_fold_fn"](model, fold_info)
    ctx_extra = (kwargs["extra_ctx_fn"](fold_info)
                 if kwargs.get("extra_ctx_fn") is not None else None)

    res, fmeta = _train_fold_blind(
        model, train_ds, val_ds, test_ds, cfg,
        all_baselines=all_baselines,
        train_subj_ids=train_subj_ids,
        train_step_fn=kwargs.get("train_step_fn"),
        train_loader_fn=kwargs.get("train_loader_fn"),
        fold_ctx_extra=ctx_extra,
    )
    np.save(fold_path, dict(
        y_true=res.y_true, y_pred=res.y_pred, y_prob=res.y_prob,
        subject_id=res.subject_id, gauge_viol=res.gauge_viol,
        gauge_viol_emp=res.gauge_viol_emp, meta=fmeta,
    ), allow_pickle=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--method", required=True, choices=[
        "pcsstnet", "pcsst_lptr_light",
        "pcsst_pmt_pc_kd", "pcsst_pmt_lp_kd",
        "pcsst_pmt_equal_kd", "pcsst_pmt_dkd",
        "pcsst_pmt_student",
        "pcsst_pmt_adaptive", "pcsst_pmt_tailkd",
        "pcsst_pmt_cbce", "pcsst_pmt_meankd",
        "pcsst_pmt_v2", "pcsst_pmt_v2_adaptive", "pcsst_pmt_v3",
    ])
    p.add_argument("--task", choices=["3class", "2class"], default="3class")
    p.add_argument("--cache", default="data/processed/wesad_cache.npz")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--outer", type=int, nargs="+", required=True,
                   help="outer test subjects for this run")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--early_stop_patience", type=int, default=12)
    p.add_argument("--inner_val_offset", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fs", type=int, default=64)
    p.add_argument("--K_subj", type=int, default=8)
    p.add_argument("--M_per", type=int, default=8)
    p.add_argument("--pcsst_tta_gauges", type=int, default=0)
    p.add_argument("--result_root",
                   default="results/doubleout_blind",
                   help="where to write the double-out student artefacts")
    p.add_argument("--doubleout_root", default="results/doubleout",
                   help="where to read double-out teacher artefacts from")
    p.add_argument("--no_resume", action="store_true")
    # PC-SSTNet defaults.
    p.add_argument("--lambda_cons", type=float, default=0.1)
    p.add_argument("--lambda_adv", type=float, default=0.1)
    p.add_argument("--lambda_sdro", type=float, default=0.1)
    p.add_argument("--lambda_phy", type=float, default=0.1)
    p.add_argument("--lambda_hsic", type=float, default=0.05)
    p.add_argument("--lambda_supcon", type=float, default=0.05)
    p.add_argument("--lambda_transport_cls", type=float, default=0.1)
    p.add_argument("--lambda_pmt_kd", type=float, default=1.0)
    p.add_argument("--lambda_pmt_dkd", type=float, default=1.0)
    p.add_argument("--pmt_dkd_alpha", type=float, default=1.0)
    p.add_argument("--pmt_dkd_beta", type=float, default=8.0)
    p.add_argument("--lambda_cbce_trans", type=float, default=0.05)
    p.add_argument("--lambda_tail_kd", type=float, default=0.10)
    p.add_argument("--tail_kd_a", type=float, default=10.0)
    p.add_argument("--tail_kd_b", type=float, default=10.0)
    p.add_argument("--lambda_mean_kd", type=float, default=0.20)
    p.add_argument("--mean_kd_entropy_tau", type=float, default=0.6)
    p.add_argument("--pmt_kd_temperature", type=float, default=2.0)
    p.add_argument("--pmt_alpha", type=float, default=0.4)
    p.add_argument("--cbce_focal_gamma", type=float, default=0.0,
                   help="PMT-LPTR-V3: focal-like exponent for Module B.")
    p.add_argument("--tail_kd_margin", type=float, default=0.0,
                   help="PMT-LPTR-V3: margin in Module A gate.")
    p.add_argument("--mean_kd_gate_sharpness", type=float, default=0.0,
                   help="PMT-LPTR-V3: sigmoid sharpness for Module D gate.")
    p.add_argument("--kd_confidence_gate", action="store_true",
                   help="PMT-LPTR-V3: confidence gate Pareto KD by "
                        "1-H(q)/logK.")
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

    style_cache = precompute_styles(args.cache)
    for s_star in args.outer:
        t0 = time.time()
        print(f"\n[doubleout-student] {args.method} outer={s_star} "
              f"seed={args.seed}", flush=True)
        try:
            run_doubleout_fold(args.method, args, args.seed, s_star,
                               style_cache)
        except Exception as e:
            import traceback
            print(f"[doubleout-student] FAIL outer={s_star}: {e}", flush=True)
            traceback.print_exc()
            continue
        print(f"[doubleout-student] DONE outer={s_star} "
              f"dt={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
