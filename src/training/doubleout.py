r"""
Strict double-out / outer-fold-internal cross-fit teacher construction.

The previous "single-out" cross-fit kept teachers blind to the *student* train
subject they predict on, but the teacher still saw the outer test subject s*
during its own training (since each per-subject teacher was held out only with
respect to that subject, not s*).  Reviewers can argue that the *parameters*
of a teacher used to construct soft labels for an outer training subject thus
indirectly depend on s*, and the resulting student loss is no longer
function-independent of the test subject.

This module constructs teachers that satisfy a stricter blind condition:

    For an outer fold s*:
        outer_pool = S \ {s*, sv}                    sv = inner-val subject
        Split outer_pool into K deterministic groups (subject-disjoint).
        For each inner group g_k:
            train teacher on (outer_pool \ g_k)      contains neither s*, sv,
                                                     nor any subject in g_k
            run inference on each subject s in g_k.
        Resulting fold_{s}.npy contains predictions from a teacher whose
        training set excludes both s and s*.

The student then loads these per-(s*, s) teacher probabilities at training
time, so the student loss for fold s* is parameter-independent of s*.

The module reuses the existing ``_train_fold_blind`` core, but bypasses the
LOSO outer driver by exposing a thin orchestrator that allows arbitrary
(train, val, infer) subject pools.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.wesad import WESADDataset
from src.training.blind_loso import (
    BlindLOSOConfig,
    FoldResult,
    _train_fold_blind,
    select_inner_val_subject,
    set_seed,
)


# ---------------------------------------------------------------------------
# Subject partitioning
# ---------------------------------------------------------------------------
def deterministic_inner_groups(
    pool: Sequence[int], K: int = 3
) -> List[List[int]]:
    """Split ``pool`` into K subject-disjoint inner groups by sorted index.

    The split is deterministic so the protocol audit can be reproduced
    bit-for-bit.  The first ``K - n_extra`` groups have ``n_per`` subjects,
    the rest have ``n_per + 1``.
    """
    pool_sorted = sorted(int(s) for s in pool)
    n = len(pool_sorted)
    if K < 1 or n < K:
        raise ValueError(f"need K>=1 and len(pool)>=K; got K={K}, n={n}")
    n_per = n // K
    extra = n - n_per * K  # last `extra` groups get one more subject
    groups: List[List[int]] = []
    cursor = 0
    for k in range(K):
        size = n_per + (1 if k >= K - extra else 0)
        groups.append(pool_sorted[cursor:cursor + size])
        cursor += size
    assert sum(len(g) for g in groups) == n
    assert sorted(int(s) for g in groups for s in g) == pool_sorted
    return groups


def doubleout_fold_split(
    test_subj: int, n_subjects: int = 15, K: int = 3,
    inner_val_offset: int = 1,
) -> Dict[str, Any]:
    """Return the canonical (sv, outer_pool, inner_groups) for an outer fold.

    The outer-fold inner validation subject ``sv`` matches what the student
    runner uses, so teacher and student share the same hyper-parameter and
    early-stopping evaluation set, and ``sv`` is excluded from every teacher
    training pool.
    """
    all_subjects = list(range(n_subjects))
    sv = select_inner_val_subject(int(test_subj), all_subjects,
                                  offset=inner_val_offset)
    pool = [s for s in all_subjects if s not in (test_subj, sv)]
    groups = deterministic_inner_groups(pool, K=K)
    return {
        "test_subj": int(test_subj),
        "val_subj": int(sv),
        "outer_pool": [int(s) for s in pool],
        "inner_groups": [[int(s) for s in g] for g in groups],
        "K": int(K),
        "n_subjects": int(n_subjects),
    }


# ---------------------------------------------------------------------------
# Single-(outer, inner-k) teacher training + per-subject save
# ---------------------------------------------------------------------------
def train_doubleout_teacher_one(
    cfg: BlindLOSOConfig,
    *,
    train_subjects: Sequence[int],
    val_subj: int,
    infer_subjects: Sequence[int],
    model_fn: Callable[..., torch.nn.Module],
    setup_fold_fn=None,
    train_loader_fn=None,
    extra_ctx_fn=None,
    train_step_fn=None,
    pass_fold_info_to_model: bool = False,
    out_dir: Path,
    outer_test_subj: int,
    leakage_audit_log: Optional[List[Dict[str, Any]]] = None,
) -> List[int]:
    """Train one teacher on ``train_subjects``, predict on each subject in
    ``infer_subjects`` independently and save ``fold_{s:02d}.npy`` per subject.

    Returns the list of subjects whose ``fold_{s:02d}.npy`` already exist or
    were freshly produced (skips trained-and-cached artefacts).

    Protocol invariants enforced here:
      * ``outer_test_subj`` MUST NOT be in ``train_subjects`` or
        ``infer_subjects`` or ``{val_subj}``.
      * No subject may appear in more than one of (train, val, infer).
    """
    train_set = set(int(s) for s in train_subjects)
    infer_set = set(int(s) for s in infer_subjects)
    val_set = {int(val_subj)}
    s_star = int(outer_test_subj)

    if s_star in (train_set | infer_set | val_set):
        raise AssertionError(
            f"double-out leakage: outer test subj {s_star} found in "
            f"train={sorted(train_set)} val={sorted(val_set)} "
            f"infer={sorted(infer_set)}"
        )
    if not train_set.isdisjoint(infer_set):
        raise AssertionError(
            f"double-out leakage: train and infer overlap "
            f"{sorted(train_set & infer_set)}"
        )
    if not train_set.isdisjoint(val_set):
        raise AssertionError(
            f"double-out leakage: train and val overlap "
            f"{sorted(train_set & val_set)}"
        )
    if not infer_set.isdisjoint(val_set):
        raise AssertionError(
            f"double-out leakage: infer and val overlap "
            f"{sorted(infer_set & val_set)}"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.task != "3class":
        suffix = f"_{cfg.task}"
    else:
        suffix = "_3class"
    expected = [
        out_dir / f"fold_{int(s):02d}.npy" for s in sorted(infer_set)
    ]
    if all(p.exists() for p in expected):
        return sorted(infer_set)

    set_seed(int(cfg.seed))

    train_ds = WESADDataset(
        cfg.cache_path, sorted(train_set), task=cfg.task)
    val_ds = WESADDataset(
        cfg.cache_path, sorted(val_set), task=cfg.task)
    test_ds = WESADDataset(
        cfg.cache_path, sorted(infer_set), task=cfg.task)

    meta = np.load(cfg.cache_path, allow_pickle=False)
    all_baselines = torch.from_numpy(meta["baselines"]).float()
    fs = int(meta["fs"])
    modalities = list(meta["modalities"])
    d = int(meta["X"].shape[-1])
    num_classes = 3 if cfg.task == "3class" else 2

    train_subj_ids = torch.tensor(sorted(train_set), dtype=torch.long)
    fold_info = {
        "test_subj": int(sorted(infer_set)[0]),
        "val_subj": int(val_subj),
        "train_subj_ids": train_subj_ids,
        "train_subj_list": sorted(train_set),
        "all_baselines": all_baselines,
        "modalities": modalities,
        "fs": fs,
        "n_train_subjects": len(train_set),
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
    from src.training.blind_loso import default_train_step
    step_fn = train_step_fn or default_train_step
    res, fmeta = _train_fold_blind(
        model, train_ds, val_ds, test_ds, cfg,
        all_baselines=all_baselines,
        train_subj_ids=train_subj_ids,
        train_step_fn=step_fn,
        train_loader_fn=train_loader_fn,
        fold_ctx_extra=ctx_extra,
    )

    # Split predictions by subject, save per-subject artefact.
    subj_arr = np.asarray(test_ds.subj, dtype=np.int64)
    saved: List[int] = []
    for s in sorted(infer_set):
        m = (subj_arr == int(s))
        if not bool(m.any()):
            continue
        rec = {
            "y_true": np.asarray(res.y_true)[m],
            "y_pred": np.asarray(res.y_pred)[m],
            "y_prob": np.asarray(res.y_prob)[m],
            "subject_id": int(s),
            "meta": {
                **fmeta,
                "outer_test_subj": s_star,
                "doubleout_train_subjects": sorted(train_set),
                "doubleout_val_subj": int(val_subj),
                "doubleout_infer_subjects": sorted(infer_set),
                "doubleout_target_subj": int(s),
            },
        }
        np.save(out_dir / f"fold_{int(s):02d}.npy", rec, allow_pickle=True)
        saved.append(int(s))

    if leakage_audit_log is not None:
        leakage_audit_log.append({
            "outer_test_subj": s_star,
            "val_subj": int(val_subj),
            "train_subjects": sorted(train_set),
            "infer_subjects": sorted(infer_set),
            "saved_subjects": saved,
            "out_dir": str(out_dir),
        })
    return saved


