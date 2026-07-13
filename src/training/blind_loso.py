"""
Strict blind nested LOSO trainer.

This is the *protocol contribution* of the paper.  Unlike the relaxed LOSO
harness in :mod:`src.method.train`, here the held-out test subject is *never*
used for any training-time signal:

    * For every outer test subject ``t``, an **inner validation subject**
      ``v(t)`` is deterministically chosen from the other 14 subjects.
    * The model is trained on the remaining 13 subjects, early-stopped on
      ``v(t)``'s cross-entropy, and (optionally) temperature-scaled on
      ``v(t)`` alone.
    * The model is evaluated **once** on ``t``.  No metric, gradient, or
      epoch-selection signal derived from ``t`` ever touches the optimiser.

The trainer also supports the same CSST/SIR/DR-CSST augmentation knobs as
:func:`src.method.train.run_loso_csst` so that *all* methods - PC-SSTNet,
CSST-Net v1, and every plain baseline - can run under the same blind harness
just by switching their hyperparameters.  This is what makes the comparisons
in the paper fair (the reviewer's "matched-protocol" requirement).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Sampler

from src.datasets.wesad import WESADDataset
from src.method.augment import (
    csst_transport,
    dr_csst_loss,
    sir_loss,
    monte_carlo_gauge_violation,
)
from src.utils.metrics import FoldResult, aggregate_loso, per_subject_table
from src.utils.seed import set_seed


# ---------------------------------------------------------------------------
# Hook signatures
# ---------------------------------------------------------------------------
ModelFactory = Callable[..., nn.Module]
SetupFoldFn = Callable[[nn.Module, Dict[str, Any]], None]
TrainLoaderFn = Callable[
    [WESADDataset, "BlindLOSOConfig", Dict[str, Any]], DataLoader]
ExtraCtxFn = Callable[[Dict[str, Any]], Dict[str, Any]]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class BlindLOSOConfig:
    cache_path: str = "data/processed/wesad_cache.npz"
    task: str = "3class"
    device: str = "cuda"

    # Optimisation
    epochs: int = 60
    batch_size: int = 64
    lr: float = 8e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    warmup_epochs: int = 3
    label_smoothing: float = 0.05
    class_weight: bool = True

    # Optional CSST / SIR / DR-CSST augmentation (0 disables)
    alpha_csst: float = 0.0
    csst_warp: float = 0.05
    lambda_sir: float = 0.0
    dro_rho: float = 0.0

    # Early stopping on the *validation subject*
    early_stop_patience: int = 12

    # Test-time augmentation
    tta_gauges: int = 0
    tta_warp: float = 0.05

    # Temperature scaling on the validation subject (improves ECE only)
    temperature_scaling: bool = True
    temperature_steps: int = 200
    temperature_lr: float = 0.01

    # Inner validation subject:  v(t) = subjects[(t + inner_val_offset) % S]
    # Fixed deterministic schedule keeps the protocol fully blind and
    # reproducible (per the user's choice).
    inner_val_offset: int = 1

    # Housekeeping
    seed: int = 0
    log_every: int = 5
    gauge_eval_mc: int = 0

    # Smoke-run / debugging knob: 0 = run all folds, otherwise stop after
    # the first ``max_folds`` outer subjects.  This is meant for end-to-end
    # validation of the experiment pipeline before launching a full sweep.
    max_folds: int = 0


# ---------------------------------------------------------------------------
# Inner validation subject selection
# ---------------------------------------------------------------------------
def select_inner_val_subject(test_subj: int,
                             all_subjects: List[int],
                             offset: int = 1) -> int:
    """Pick the inner validation subject for outer test subject ``test_subj``.

    The schedule is deterministic: ``v = all_subjects[(idx_t + offset) % S]``
    where ``idx_t`` is the position of ``test_subj`` in ``all_subjects``.
    Skips ``test_subj`` itself if collision occurs.
    """
    if test_subj not in all_subjects:
        raise ValueError(f"test_subj {test_subj} not in {all_subjects}")
    idx_t = all_subjects.index(test_subj)
    S = len(all_subjects)
    v_idx = (idx_t + offset) % S
    if all_subjects[v_idx] == test_subj:
        v_idx = (v_idx + 1) % S
    return all_subjects[v_idx]


# ---------------------------------------------------------------------------
# Temperature scaling on the validation subject
# ---------------------------------------------------------------------------
class _TemperatureModel(nn.Module):
    def __init__(self, model: nn.Module, init: float = 1.0):
        super().__init__()
        self.model = model
        self.log_T = nn.Parameter(torch.tensor(float(np.log(init))))

    def forward(self, x):
        logits = self.model(x)
        T = torch.exp(self.log_T).clamp(0.05, 10.0)
        return logits / T

    def temperature(self) -> float:
        return float(torch.exp(self.log_T).item())


def _fit_temperature(model: nn.Module, val_loader: DataLoader,
                     device: torch.device, steps: int = 200,
                     lr: float = 0.01) -> float:
    """Optimise a single scalar temperature T on the validation subject."""
    was_training = model.training
    req_grad = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    logits_cache = []
    y_cache = []
    with torch.no_grad():
        for x, _b, y, _ in val_loader:
            logits_cache.append(model(x.to(device)).detach())
            y_cache.append(y.to(device))
    if not logits_cache:
        for p, flag in zip(model.parameters(), req_grad):
            p.requires_grad_(flag)
        model.train(was_training)
        return 1.0

    logits_val = torch.cat(logits_cache, dim=0)
    y_val = torch.cat(y_cache, dim=0)
    log_T = nn.Parameter(torch.zeros((), device=device))
    opt = torch.optim.LBFGS([log_T], lr=lr, max_iter=steps)
    loss_fn = nn.CrossEntropyLoss()

    def _closure():
        opt.zero_grad()
        T = torch.exp(log_T).clamp(0.05, 10.0)
        loss = loss_fn(logits_val / T, y_val)
        loss.backward()
        return loss

    try:
        opt.step(_closure)
        return float(torch.exp(log_T.detach()).clamp(0.05, 10.0).item())
    except RuntimeError:
        # LBFGS occasionally fails to converge; fallback to T=1.
        return 1.0
    finally:
        for p, flag in zip(model.parameters(), req_grad):
            p.requires_grad_(flag)
        model.train(was_training)


# ---------------------------------------------------------------------------
# Training step (cross-entropy + optional CSST/SIR/DR)
# ---------------------------------------------------------------------------
TrainStepFn = Callable[
    [nn.Module, Dict[str, Any], "BlindLOSOConfig", Dict[str, Tensor]],
    Tuple[Tensor, Dict[str, float]]
]


def default_train_step(model: nn.Module,
                       batch: Dict[str, Any],
                       cfg: BlindLOSOConfig,
                       ctx: Dict[str, Tensor]) -> Tuple[Tensor, Dict[str, float]]:
    """Default per-batch loss: CE (+ optional CSST view + SIR + DR-CSST)."""
    x = batch["x"]; y = batch["y"]; subj = batch["subj"]
    loss_fn = ctx["loss_fn"]
    loss_fn_none = ctx["loss_fn_none"]
    all_baselines = ctx["all_baselines"]
    train_subj_ids = ctx["train_subj_ids"]

    logits_clean = model(x)
    loss = loss_fn(logits_clean, y)
    parts: Dict[str, float] = {"cls": float(loss.item())}

    if cfg.alpha_csst > 0:
        x_t = csst_transport(x, subj, all_baselines, train_subj_ids,
                             warp_strength=cfg.csst_warp, time_warp=True)
        logits_t = model(x_t)
        if cfg.dro_rho and cfg.dro_rho > 0:
            per_l = loss_fn_none(logits_t, y)
            l_csst = dr_csst_loss(per_l, rho=cfg.dro_rho)
        else:
            l_csst = loss_fn(logits_t, y)
        loss = loss + cfg.alpha_csst * l_csst
        parts["csst"] = float(l_csst.item())

    if cfg.lambda_sir > 0:
        l_sir = sir_loss(model, x, subj, all_baselines, train_subj_ids,
                          warp_strength=cfg.csst_warp)
        loss = loss + cfg.lambda_sir * l_sir
        parts["sir"] = float(l_sir.item())

    return loss, parts


# ---------------------------------------------------------------------------
# Per-fold training under strict blind protocol
# ---------------------------------------------------------------------------
def _evaluate_loader(model: nn.Module,
                     loader: DataLoader,
                     device: torch.device,
                     loss_fn: nn.Module) -> float:
    """Mean cross-entropy on a loader.  Used for inner validation early
    stopping (NEVER on the held-out test subject in this trainer)."""
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for x, _b, y, _ in loader:
            x = x.to(device); y = y.to(device)
            l = loss_fn(model(x), y)
            total += float(l.item()) * int(y.shape[0])
            n += int(y.shape[0])
    return total / max(1, n)


def _run_inference(model: nn.Module,
                   loader: DataLoader,
                   device: torch.device,
                   cfg: BlindLOSOConfig,
                   all_baselines: Tensor,
                   train_subj_ids: Tensor,
                   temperature: float = 1.0,
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward pass on a loader, optionally with TTA and temperature scaling.

    For PC-SSTNet (``hasattr(model, 'transport')``) we use a *safe* TTA
    that does NOT change the physiological style of the input: each TTA
    round applies a small random monotone time warp plus a tiny additive
    Gaussian jitter (std=``cfg.tta_warp``).  Cross-subject style
    transport at test time was tried and rejected because it shifts the
    subject style to a training subject and so introduces a train/test
    style mismatch on a 15-subject panel.  For legacy mean/std-CSST
    baselines the analytical ``csst_transport`` is used as before.
    """
    model.eval()
    K = max(0, int(cfg.tta_gauges))
    yt, yp, ypr = [], [], []
    use_safe_tta = (K > 0) and hasattr(model, "transport")
    use_legacy_tta = (K > 0) and (not use_safe_tta) and (cfg.alpha_csst > 0)
    with torch.no_grad():
        for x, _b, y, subj in loader:
            x = x.to(device); subj = subj.to(device)
            logits = model(x) / temperature
            prob_sum = logits.softmax(dim=-1)
            if use_safe_tta:
                B, T, d = x.shape
                warp_std = float(getattr(cfg, "tta_warp", 0.05))
                jitter_std = warp_std * 0.5
                for _ in range(K):
                    # 1. additive Gaussian jitter (small)
                    x_aug = x + jitter_std * torch.randn_like(x)
                    # 2. small monotone time warp
                    raw = warp_std * torch.randn(B, T, device=x.device,
                                                  dtype=x.dtype)
                    incr = F.softplus(raw)
                    cum = torch.cumsum(incr, dim=1)
                    cum = (cum - cum[:, :1]) / cum[:, -1:].clamp_min(1e-8)
                    idx = cum * (T - 1)
                    ilo = idx.floor().long().clamp(0, T - 1)
                    ihi = (ilo + 1).clamp(0, T - 1)
                    alpha = (idx - ilo.float()).unsqueeze(-1)
                    ilo_e = ilo.unsqueeze(-1).expand(-1, -1, d)
                    ihi_e = ihi.unsqueeze(-1).expand(-1, -1, d)
                    x_aug = (torch.gather(x_aug, 1, ilo_e) +
                             alpha * (torch.gather(x_aug, 1, ihi_e) -
                                      torch.gather(x_aug, 1, ilo_e)))
                    prob_sum = prob_sum + (
                        model(x_aug) / temperature).softmax(dim=-1)
                prob_sum = prob_sum / (K + 1)
            elif use_legacy_tta:
                for _ in range(K):
                    x_aug = csst_transport(
                        x, subj, all_baselines, train_subj_ids,
                        warp_strength=cfg.tta_warp, time_warp=True,
                    )
                    prob_sum = prob_sum + (model(x_aug) / temperature).softmax(dim=-1)
                prob_sum = prob_sum / (K + 1)
            prob = prob_sum.cpu().numpy()
            yt.append(y.numpy()); yp.append(prob.argmax(axis=1)); ypr.append(prob)
    return (np.concatenate(yt), np.concatenate(yp), np.concatenate(ypr))


def _train_fold_blind(
    model: nn.Module,
    train_ds: WESADDataset,
    val_ds: WESADDataset,
    test_ds: WESADDataset,
    cfg: BlindLOSOConfig,
    all_baselines: Tensor,
    train_subj_ids: Tensor,
    train_step_fn: TrainStepFn = default_train_step,
    train_loader_fn: Optional[TrainLoaderFn] = None,
    fold_ctx_extra: Optional[Dict[str, Any]] = None,
) -> Tuple[FoldResult, Dict[str, Any]]:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    all_baselines = all_baselines.to(device)
    train_subj_ids = train_subj_ids.to(device)

    # Strict-blind assertions: the test subject MUST NOT be in the training
    # or validation set.  These guard against accidental relaxation.
    test_subjects_set = set(int(s) for s in test_ds.subjects)
    val_subjects_set = set(int(s) for s in val_ds.subjects)
    train_subjects_set = set(int(s) for s in train_ds.subjects)
    assert test_subjects_set.isdisjoint(train_subjects_set), \
        f"test subj {test_subjects_set} leaked into train {train_subjects_set}"
    assert test_subjects_set.isdisjoint(val_subjects_set), \
        f"test subj {test_subjects_set} leaked into val {val_subjects_set}"
    assert val_subjects_set.isdisjoint(train_subjects_set), \
        f"val subj {val_subjects_set} leaked into train {train_subjects_set}"

    if train_loader_fn is not None:
        train_loader = train_loader_fn(train_ds, cfg, fold_ctx_extra or {})
    else:
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=0, pin_memory=True, drop_last=False,
        )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    ls = float(cfg.label_smoothing)
    if cfg.class_weight:
        cnt = np.bincount(train_ds.y, minlength=train_ds.num_classes)
        cw = cnt.sum() / (len(cnt) * cnt + 1e-9)
        cw_t = torch.tensor(cw, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=cw_t, label_smoothing=ls)
        loss_fn_none = nn.CrossEntropyLoss(
            weight=cw_t, reduction="none", label_smoothing=ls)
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=ls)
        loss_fn_none = nn.CrossEntropyLoss(reduction="none", label_smoothing=ls)

    val_loss_fn = nn.CrossEntropyLoss()  # unweighted, label-smooth-free
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.weight_decay)
    cosine_T = max(1, cfg.epochs - cfg.warmup_epochs)
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cosine_T)

    best_state: Optional[dict] = None
    best_val_loss = float("inf")
    best_epoch = 0
    patience = 0
    es_enabled = cfg.early_stop_patience > 0

    cnt_arr = np.bincount(train_ds.y, minlength=train_ds.num_classes).astype(
        np.float32)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(cnt_arr, 1.0))
    inv_sqrt = inv_sqrt / max(float(inv_sqrt.mean()), 1e-9)
    cls_inv_sqrt_w = torch.tensor(inv_sqrt, dtype=torch.float32, device=device)

    ctx: Dict[str, Any] = {
        "loss_fn": loss_fn,
        "loss_fn_none": loss_fn_none,
        "all_baselines": all_baselines,
        "train_subj_ids": train_subj_ids,
        "cls_inv_sqrt_w": cls_inv_sqrt_w,
    }
    if fold_ctx_extra:
        ctx.update(fold_ctx_extra)

    for ep in range(1, cfg.epochs + 1):
        if cfg.warmup_epochs > 0 and ep <= cfg.warmup_epochs:
            for pg in opt.param_groups:
                pg["lr"] = cfg.lr * ep / cfg.warmup_epochs

        model.train()
        ep_loss, n_batch = 0.0, 0
        for batch_items in train_loader:
            teacher_prob = teacher_pc = teacher_lp = None
            if len(batch_items) == 6:
                (x, _base, y, subj, teacher_pc, teacher_lp) = batch_items
            elif len(batch_items) == 5:
                (x, _base, y, subj, teacher_prob) = batch_items
            else:
                (x, _base, y, subj) = batch_items
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            subj = subj.to(device, non_blocking=True)
            batch = {"x": x, "y": y, "subj": subj, "epoch": ep}
            if teacher_prob is not None:
                batch["teacher_prob"] = teacher_prob.to(device, non_blocking=True)
            if teacher_pc is not None and teacher_lp is not None:
                batch["teacher_pc_prob"] = teacher_pc.to(device, non_blocking=True)
                batch["teacher_lp_prob"] = teacher_lp.to(device, non_blocking=True)
            loss, _parts = train_step_fn(model, batch, cfg, ctx)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            ep_loss += float(loss.item()); n_batch += 1

        if ep > cfg.warmup_epochs:
            cosine_sched.step()

        # Validation-subject early stopping (NOT test subject)
        val_loss = _evaluate_loader(model, val_loader, device, val_loss_fn)
        if cfg.log_every and (ep % cfg.log_every == 0 or ep == cfg.epochs):
            print(f"    ep {ep:3d}: train={ep_loss/max(1,n_batch):.4f} "
                  f"val={val_loss:.4f}", flush=True)
        if es_enabled:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if patience >= cfg.early_stop_patience:
                if cfg.log_every:
                    print(f"    early stop at ep {ep} (best ep={best_epoch}, "
                          f"val={best_val_loss:.4f})", flush=True)
                break

    if es_enabled and best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Temperature scaling fitted on validation subject only (no test info)
    temperature = 1.0
    if cfg.temperature_scaling:
        try:
            temperature = _fit_temperature(
                model, val_loader, device,
                steps=cfg.temperature_steps, lr=cfg.temperature_lr,
            )
        except Exception as e:
            print(f"    [warn] temperature scaling failed: {e}", flush=True)
            temperature = 1.0

    # Final test-time inference (single evaluation on the held-out subject)
    yt, yp, ypr = _run_inference(
        model, test_loader, device, cfg, all_baselines, train_subj_ids,
        temperature=temperature,
    )

    gv_emp = None
    if cfg.gauge_eval_mc > 0:
        try:
            x0, _b0, _, s0 = next(iter(test_loader))
            x0 = x0.to(device); s0 = s0.to(device)
            n0 = min(32, x0.shape[0])
            x0, s0 = x0[:n0], s0[:n0]
            gv_emp = monte_carlo_gauge_violation(
                model, x0, s0, all_baselines, train_subj_ids,
                n_gauges=cfg.gauge_eval_mc, warp_strength=cfg.csst_warp,
            )
        except StopIteration:
            pass

    fold = FoldResult(
        subject_id=int(test_ds.subjects[0]),
        y_true=yt, y_pred=yp, y_prob=ypr,
        gauge_viol=None, gauge_viol_emp=gv_emp,
    )
    meta = {
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "temperature": float(temperature),
        "val_subjects": sorted(val_subjects_set),
        "train_subjects": sorted(train_subjects_set),
        "test_subjects": sorted(test_subjects_set),
    }
    return fold, meta


# ---------------------------------------------------------------------------
# Outer LOSO driver
# ---------------------------------------------------------------------------
def run_loso_blind(
    model_fn: Callable[..., nn.Module],
    name: str,
    cfg: BlindLOSOConfig,
    result_dir: str = "results/blind",
    resume: bool = True,
    train_step_fn: TrainStepFn = default_train_step,
    setup_fold_fn: Optional[SetupFoldFn] = None,
    train_loader_fn: Optional[TrainLoaderFn] = None,
    extra_ctx_fn: Optional[ExtraCtxFn] = None,
    pass_fold_info_to_model: bool = False,
) -> Dict[str, Any]:
    """Run strict blind nested LOSO over all subjects in the cache.

    The protocol is documented at module level.  Per-fold tensors are written
    to ``{result_dir}/{name}/fold_{test_subj:02d}.npy`` and the aggregate
    summary to ``summary.json``.  ``per_fold_meta.json`` records, for every
    fold, the inner validation subject id, the best epoch, the temperature,
    and the train/val/test subject sets (audit trail for the blind claim).
    """
    set_seed(cfg.seed)
    result_dir_p = Path(result_dir) / name
    result_dir_p.mkdir(parents=True, exist_ok=True)

    meta = np.load(cfg.cache_path, allow_pickle=False)
    d = int(meta["X"].shape[-1])
    n_subjects = int(meta["baselines"].shape[0])
    fs = int(meta["fs"])
    modalities = list(meta["modalities"])
    num_classes = 3 if cfg.task == "3class" else 2

    all_baselines = torch.from_numpy(meta["baselines"]).float()
    all_subjects = list(range(n_subjects))

    folds: List[FoldResult] = []
    fold_meta: List[Dict[str, Any]] = []
    start = time.time()
    max_folds = int(getattr(cfg, "max_folds", 0) or 0)
    for si in range(n_subjects):
        if max_folds > 0 and len(folds) >= max_folds:
            print(f"[{name}] max_folds={max_folds} reached, stopping.",
                  flush=True)
            break
        test_subj = si
        val_subj = select_inner_val_subject(test_subj, all_subjects,
                                            offset=cfg.inner_val_offset)
        train_subj = [j for j in all_subjects if j not in (test_subj, val_subj)]
        train_subj_ids = torch.tensor(train_subj, dtype=torch.long)
        train_ds = WESADDataset(cfg.cache_path, train_subj, task=cfg.task)
        val_ds = WESADDataset(cfg.cache_path, [val_subj], task=cfg.task)
        test_ds = WESADDataset(cfg.cache_path, [test_subj], task=cfg.task)
        if len(test_ds) == 0:
            continue

        fold_path = result_dir_p / f"fold_{si:02d}.npy"
        if resume and fold_path.exists():
            d_ = np.load(fold_path, allow_pickle=True).item()
            folds.append(FoldResult(
                subject_id=int(d_["subject_id"]),
                y_true=np.asarray(d_["y_true"]),
                y_pred=np.asarray(d_["y_pred"]),
                y_prob=np.asarray(d_["y_prob"]),
                gauge_viol=d_.get("gauge_viol"),
                gauge_viol_emp=d_.get("gauge_viol_emp"),
            ))
            if "meta" in d_:
                fold_meta.append(d_["meta"])
            print(f"[{name}] fold {si+1}/{n_subjects} (cached, "
                  f"test={test_subj}, val={val_subj})", flush=True)
            continue

        print(f"[{name}] fold {si+1}/{n_subjects} | test={test_subj} "
              f"val={val_subj} train={train_subj} "
              f"(train_n={len(train_ds)}, val_n={len(val_ds)}, "
              f"test_n={len(test_ds)})", flush=True)
        try:
            fold_info = {
                "test_subj": test_subj,
                "val_subj": val_subj,
                "train_subj_ids": train_subj_ids,
                "train_subj_list": train_subj,
                "all_baselines": all_baselines,
                "modalities": modalities,
                "fs": fs,
                "n_train_subjects": len(train_subj),
                "num_classes": num_classes,
                "d": d,
                "cache_path": cfg.cache_path,
                "task": cfg.task,
            }
            if pass_fold_info_to_model:
                model = model_fn(d, num_classes, fs, modalities, fold_info)
            else:
                model = model_fn(d, num_classes, fs, modalities)
            if setup_fold_fn is not None:
                setup_fold_fn(model, fold_info)
            ctx_extra = extra_ctx_fn(fold_info) if extra_ctx_fn else None
            res, fmeta = _train_fold_blind(
                model, train_ds, val_ds, test_ds, cfg,
                all_baselines=all_baselines,
                train_subj_ids=train_subj_ids,
                train_step_fn=train_step_fn,
                train_loader_fn=train_loader_fn,
                fold_ctx_extra=ctx_extra,
            )
            folds.append(res)
            fold_meta.append(fmeta)
            np.save(fold_path, dict(
                y_true=res.y_true, y_pred=res.y_pred, y_prob=res.y_prob,
                subject_id=res.subject_id, gauge_viol=res.gauge_viol,
                gauge_viol_emp=res.gauge_viol_emp, meta=fmeta,
            ), allow_pickle=True)
        except Exception as e:
            import traceback
            print(f"[{name}] fold {si+1}/{n_subjects} FAILED: {e}",
                  flush=True)
            traceback.print_exc()
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize(); torch.cuda.empty_cache()
            except Exception:
                pass
            continue

    if not folds:
        print(f"[{name}] NO FOLDS - aborting.", flush=True)
        return {"name": name, "elapsed_sec": time.time() - start}

    agg = aggregate_loso(folds, num_classes=num_classes)
    agg["name"] = name
    agg["protocol"] = "strict_blind_nested_loso"
    agg["elapsed_sec"] = time.time() - start
    agg["config"] = asdict(cfg)
    agg["per_subject_table"] = per_subject_table(folds, num_classes=num_classes)

    def _json_default(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.float32, np.float64)): return float(o)
        if isinstance(o, (np.int32, np.int64)): return int(o)
        raise TypeError(type(o))
    with open(result_dir_p / "summary.json", "w") as fh:
        json.dump(agg, fh, indent=2, default=_json_default)
    with open(result_dir_p / "per_fold_meta.json", "w") as fh:
        json.dump(fold_meta, fh, indent=2, default=_json_default)

    print(f"[{name}] DONE. acc={agg['acc']['mean']:.4f} "
          f"f1={agg['f1_macro']['mean']:.4f} "
          f"worst_acc={agg['worst_subject_acc']:.4f} "
          f"worst_f1={agg['worst_subject_f1']:.4f}", flush=True)
    return agg
