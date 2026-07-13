"""
PC-SSTNet: a single, canonical physiology-aware blind subject-generalised
network.

Components (all enabled by default; per-row ablations switch them off):

    1. Physiology-Constrained Subject Style Transport (PC-SST) with
       *hard* target sampling driven by the joint of (a) inter-subject
       physiological-style distance and (b) an EMA per-subject loss
       tracker.  This trains the encoder on the physiological styles it
       currently struggles with most.

    2. A FiLM-bounded residual on top of the analytical AdaIN-style
       affine transport, so the learnable transformation cannot dominate
       the physiologically interpretable component.

    3. *Class-conditional* subject independence (cHSIC): a kernel
       independence penalty between the content embedding and the
       subject indicator computed *within each affect class*, so the
       regulariser cannot strip label-discriminative physiological
       signal.  The unconditional HSIC is kept as the no-cHSIC ablation.

    4. *Cross-subject supervised contrastive* loss: pairs sharing a
       label but coming from different subjects (and the corresponding
       transported counterpart) are pulled together; different-label
       pairs are pushed apart.  Directly shapes the embedding geometry
       toward subject-invariant per-class clusters.

    5. *Tail-aware subject risk*: Subject-CVaR over the worst-fraction
       subjects PLUS an explicit per-subject variance penalty, so the
       optimiser pressure is bi-objective: lower the worst tail AND
       flatten the per-subject standard deviation.

    6. *Soft-margin physiological preservation* (hinge log-PSD loss
       with a tube margin) acting as a sanity guardrail on PC-SST.

The style encoder, FiLM head and content encoder are jointly optimised;
auxiliary losses are cosine-warmed from zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.method.disentangle import (
    GradientReversalLayer,
    SubjectDiscriminator,
    class_conditional_hsic_loss,
    consistency_loss,
    cross_subject_supcon_loss,
    hsic_subject_loss,
    map_global_to_local,
)
from src.method.model import CSSTNet
from src.method.pc_sst import FiLMHead, PCSSTBatchInfo, StyleEncoder, pc_sst_transport
from src.method.phy_loss import PhyLossConfig, phy_loss
from src.method.sdro import (
    cvar_loss_with_ema,
    dro_loss_with_ema,
    per_subject_mean,
    subject_cvar,
    subject_level_dro,
    tail_aware_subject_loss,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class PCSSTNetConfig:
    """Configuration for the canonical PC-SSTNet training step.

    Default values reflect the canonical configuration used in the
    headline table.  Each named ablation row in the experiments script
    flips exactly one flag to falsify the contribution of that
    component.
    """
    # Architecture
    d: int = 3
    num_classes: int = 3
    conv_channels: Sequence[int] = field(default_factory=lambda: (64, 128, 256))
    lstm_hidden: int = 128
    lstm_layers: int = 2
    dropout: float = 0.2
    e_dim: int = 32

    # Style transport
    use_film: bool = True
    pcsst_warp: float = 0.05
    pcsst_time_warp: bool = True
    # Uniform target sampling is the empirically best default; on a
    # 15-subject panel "hard" sampling (style-distance + EMA-loss biased)
    # introduces enough train-time variance that it loses mean
    # accuracy and worst-subject accuracy.  We therefore default to
    # uniform sampling and expose ``hard_transport`` as an ablation
    # toggle in the paper.
    hard_transport: bool = False
    hard_eta_dist: float = 1.0
    hard_beta_loss: float = 0.5

    # Loss weights (peaks); auxiliary losses are cosine-warmed from 0.
    # Defaults tuned for low seed-to-seed variance: cls keeps the dominant
    # share of the gradient throughout training, auxiliary regularisers
    # land at gentle peak values once classification has converged.
    lambda_cons: float = 0.5
    lambda_adv: float = 0.5
    lambda_sdro: float = 0.5
    lambda_phy: float = 0.2
    lambda_hsic: float = 0.5
    lambda_supcon: float = 0.3
    # Label-preserving transport risk: a direct CE on the PC-SST counterfactual
    # view.  Set to 0.1 by LPTR-light and the PMT student.
    lambda_transport_cls: float = 0.0
    lambda_pmt_kd: float = 0.0
    lambda_pmt_dkd: float = 0.0
    pmt_kd_temperature: float = 1.0
    pmt_dkd_alpha: float = 1.0
    pmt_dkd_beta: float = 8.0

    # PMT-LPTR-v2 surgical add-ons.
    # ``lambda_cbce_trans``: light class-balanced CE on the transported view
    # with inverse-sqrt class frequency weights.  Intended as a small
    # macro-F1 corrector that does not destabilise the average risk.
    # ``lambda_tail_kd``: agreement-gated KD that pulls the student toward
    # the LPTR-light teacher only on samples where LPTR-light is more
    # reliable than PC-SSTNet (higher posterior on the true class and
    # lower entropy).  ``tail_kd_soft_mask`` switches between a hard
    # 0/1 indicator and a sigmoid-smoothed gate.
    # ``lambda_mean_kd``: confidence-gated KD anchor on the PC-SSTNet
    # teacher to guard the average risk against tail-side regularisers.
    lambda_cbce_trans: float = 0.0
    lambda_tail_kd: float = 0.0
    tail_kd_soft_mask: bool = True
    tail_kd_a: float = 8.0
    tail_kd_b: float = 4.0
    lambda_mean_kd: float = 0.0
    mean_kd_entropy_tau: float = 0.6

    # PMT-LPTR-v3 low-risk extensions (each defaults to a no-op).  Each
    # extension is gated and additive: enabling all of them simultaneously
    # recovers the V2 objective in the limit ``cbce_focal_gamma->0``,
    # ``tail_kd_margin->0``, ``mean_kd_gate_sharpness->0`` and
    # ``kd_confidence_gate=False``.
    cbce_focal_gamma: float = 0.0     # focal-lite term on Module B
    tail_kd_margin: float = 0.0       # margin inside Module A's sigmoid gate
    mean_kd_gate_sharpness: float = 0.0  # sigmoid sharpness for Module D's
                                          # gate; 0 = hard threshold (V2)
    kd_confidence_gate: bool = False  # weight Pareto KD by (1 - H(q)/logK)

    # Adaptive Pareto teacher fusion (PMT-adaptive).  Per-sample alpha
    # interpolates between the mean teacher (PCSSTNet) and the tail teacher
    # (LPTR-light) as a function of teacher uncertainty and disagreement.
    pmt_adaptive_alpha: bool = False
    pmt_alpha_base: float = 0.4
    pmt_alpha_beta_entropy: float = 0.4
    pmt_alpha_beta_disagree: float = 0.4
    pmt_alpha_floor: float = 0.2
    pmt_alpha_ceil: float = 0.8

    sdro_rho: float = 1.0

    # Worst-subject objective: tail-aware (default) vs CVaR-only vs log-mean-exp
    use_tail_aware: bool = True       # CVaR + per-subject variance penalty
    use_cvar: bool = True              # if False, falls back to log-mean-exp
    cvar_alpha: float = 0.3
    tail_lambda_var: float = 0.7
    tail_tau: float = 0.7

    # Subject independence: class-conditional HSIC (default) vs HSIC vs GRL+CE
    use_chsic: bool = True             # class-conditional HSIC
    use_hsic: bool = True              # marginal HSIC (used when use_chsic=False)

    # Cross-subject supervised contrastive
    use_supcon: bool = True
    supcon_temperature: float = 0.07

    # Per-subject loss estimator: EMA tracker (default) vs group-balanced sampler
    use_ema_sdro: bool = True

    consistency_mode: str = "l2_norm"

    # Phy loss internals
    phy_psd_weight: float = 1.0
    phy_rpeak_weight: float = 0.0
    phy_n_fft: int = 512
    phy_margin: float = 0.3

    # Schedules
    warmup_lambda_epochs: int = 10
    grl_warmup_epochs: int = 10

    # Modalities
    modalities: Sequence[str] = field(default_factory=lambda: ("ECG", "EDA", "Resp"))
    fs: int = 64

    # Component-level ablation switches (all True in the canonical config).
    enable_pc_sst: bool = True
    enable_disentangle: bool = True   # cHSIC/HSIC/GRL + consistency + supcon
    enable_phy: bool = True
    enable_sdro: bool = True


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class PCSSTNet(nn.Module):
    """PC-SSTNet wires the existing CSST-Net trunk as the content encoder
    and adds a style encoder, a FiLM head, a subject discriminator
    (used only by the no-cHSIC/no-HSIC ablation branch), and a
    classifier.
    """

    def __init__(self, cfg: PCSSTNetConfig, z_dim: int,
                 n_train_subjects: int):
        super().__init__()
        self.cfg = cfg
        self._trunk = CSSTNet(
            d=cfg.d, num_classes=cfg.num_classes,
            conv_channels=tuple(cfg.conv_channels),
            lstm_hidden=cfg.lstm_hidden,
            lstm_layers=cfg.lstm_layers,
            dropout=cfg.dropout,
        )
        self.feat_dim = self._trunk.feat_dim
        self.classifier = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(self.feat_dim, cfg.num_classes),
        )
        self.style_encoder = StyleEncoder(z_dim=z_dim, e_dim=cfg.e_dim)
        self.film = FiLMHead(e_dim=cfg.e_dim, n_channels=cfg.d)
        self.grl = GradientReversalLayer(lambd=0.0)
        self.discriminator = SubjectDiscriminator(
            h_dim=self.feat_dim, n_train_subjects=n_train_subjects)
        self.register_buffer("all_baselines", torch.zeros(0))
        self.register_buffer("all_styles", torch.zeros(0))
        self.register_buffer("train_subj_ids", torch.zeros(0, dtype=torch.long))

    def attach_fold_buffers(self, all_baselines: Tensor, all_styles: Tensor,
                            train_subj_ids: Tensor) -> None:
        self.all_baselines = all_baselines.detach().clone().to(self._device())
        self.all_styles = all_styles.detach().clone().to(self._device())
        self.train_subj_ids = train_subj_ids.detach().clone().long().to(
            self._device())

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def features(self, x: Tensor) -> Tensor:
        return self._trunk.features(x)

    def forward(self, x: Tensor, x_baseline: Optional[Tensor] = None) -> Tensor:
        h = self._trunk.features(x)
        return self.classifier(h)

    def transport(self, x: Tensor, subj_ids: Tensor,
                  use_film: Optional[bool] = None,
                  time_warp: Optional[bool] = None,
                  ema_loss_per_subj: Optional[Tensor] = None,
                  ) -> Tuple[Tensor, PCSSTBatchInfo]:
        if use_film is None:
            use_film = self.cfg.use_film
        if time_warp is None:
            time_warp = self.cfg.pcsst_time_warp
        return pc_sst_transport(
            x, subj_ids,
            all_baselines=self.all_baselines,
            all_styles=self.all_styles,
            training_subjects=self.train_subj_ids,
            style_encoder=self.style_encoder,
            film_head=self.film,
            warp_strength=self.cfg.pcsst_warp,
            time_warp=time_warp,
            use_film=use_film,
            hard_sampling=self.cfg.hard_transport,
            ema_loss_per_subj=ema_loss_per_subj,
            hard_eta_dist=self.cfg.hard_eta_dist,
            hard_beta_loss=self.cfg.hard_beta_loss,
        )


# ---------------------------------------------------------------------------
# Cosine annealing helper
# ---------------------------------------------------------------------------
def _cosine_warmup(epoch: int, warmup_epochs: int) -> float:
    if warmup_epochs <= 0:
        return 1.0
    if epoch >= warmup_epochs:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * epoch / warmup_epochs))


def _adaptive_pareto_alpha(
    teacher_pc: Tensor,
    teacher_lp: Tensor,
    *,
    base: float,
    beta_h: float,
    beta_kl: float,
    floor: float,
    ceil: float,
    num_classes: int,
) -> Tensor:
    """Per-sample alpha that interpolates the mean and tail teachers.

    alpha rises with PCSSTNet teacher entropy (uncertainty) and with the
    KL divergence between the two teachers (disagreement); it is clipped to
    a conservative range so the student keeps a sensible mean-tail balance.
    """
    log_pc = teacher_pc.clamp_min(1e-6).log()
    log_lp = teacher_lp.clamp_min(1e-6).log()
    h_pc = -(teacher_pc * log_pc).sum(dim=-1)
    h_max = math.log(max(int(num_classes), 2))
    h_norm = (h_pc / h_max).clamp(0.0, 1.0)
    kl_pc_lp = (teacher_pc * (log_pc - log_lp)).sum(dim=-1).clamp_min(0.0)
    kl_mean = kl_pc_lp.detach().mean().clamp_min(1e-6)
    kl_norm = (kl_pc_lp / kl_mean - 1.0).clamp(-1.0, 1.0)
    alpha = base + beta_h * (h_norm - 0.5) + beta_kl * kl_norm
    return alpha.clamp(floor, ceil)


def _probability_dkd_loss(
    logits: Tensor,
    teacher_prob: Tensor,
    y: Tensor,
    *,
    temperature: float,
    alpha: float,
    beta: float,
) -> Tensor:
    """Decoupled KD over stored teacher probabilities.

    Original DKD is formulated with teacher logits.  Our double-out artefacts
    intentionally store only calibrated probabilities, so this implements the
    same target/non-target decomposition on probability targets.
    """
    temp = max(float(temperature), 1e-6)
    q = teacher_prob.clamp_min(1e-6)
    q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    p = F.softmax(logits / temp, dim=-1).clamp_min(1e-6)
    one_hot = F.one_hot(y, num_classes=q.shape[-1]).bool()

    p_t = p.gather(1, y.unsqueeze(1)).clamp(1e-6, 1.0 - 1e-6)
    q_t = q.gather(1, y.unsqueeze(1)).clamp(1e-6, 1.0 - 1e-6)
    p_bin = torch.cat([p_t, 1.0 - p_t], dim=1)
    q_bin = torch.cat([q_t, 1.0 - q_t], dim=1)
    tckd = F.kl_div(p_bin.log(), q_bin, reduction="batchmean")

    p_nt = p.masked_fill(one_hot, 0.0)
    q_nt = q.masked_fill(one_hot, 0.0)
    p_nt = p_nt / p_nt.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    q_nt = q_nt / q_nt.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    nckd = F.kl_div(p_nt.clamp_min(1e-6).log(), q_nt, reduction="batchmean")
    return (float(alpha) * tckd + float(beta) * nckd) * (temp * temp)


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------
def make_pcsstnet_train_step(cfg: PCSSTNetConfig):
    """Return a train_step compatible with ``run_loso_blind``.

    Steps per batch:
        L_cls       : CE on the clean pass
        L_supcon    : cross-subject supervised contrastive on (clean, transported)
        L_cons      : feature consistency between clean and transported views
        L_cHSIC     : class-conditional HSIC (or marginal HSIC / GRL+CE)
        L_phy       : soft-margin log-PSD preservation between x and T(x)
        L_subj      : tail-aware subject risk (CVaR + variance, EMA-tracked)
    """
    def step(model, batch, train_cfg, ctx) -> Tuple[Tensor, Dict[str, float]]:
        x = batch["x"]; y = batch["y"]; subj = batch["subj"]
        ep = batch.get("epoch", 1)
        loss_fn = ctx["loss_fn"]
        loss_fn_none = ctx["loss_fn_none"]

        # --- clean pass ------------------------------------------------------
        h_clean = model.features(x)
        logits_clean = model.classifier(h_clean)
        l_cls = loss_fn(logits_clean, y)
        total = l_cls
        parts: Dict[str, float] = {"cls": float(l_cls.item())}

        teacher_pc = batch.get("teacher_pc_prob")
        teacher_lp = batch.get("teacher_lp_prob")
        teacher_prob = batch.get("teacher_prob")
        if cfg.lambda_pmt_kd > 0 or cfg.lambda_pmt_dkd > 0:
            q = None
            if teacher_pc is not None and teacher_lp is not None:
                if cfg.pmt_adaptive_alpha:
                    alpha_vec = _adaptive_pareto_alpha(
                        teacher_pc, teacher_lp,
                        base=float(cfg.pmt_alpha_base),
                        beta_h=float(cfg.pmt_alpha_beta_entropy),
                        beta_kl=float(cfg.pmt_alpha_beta_disagree),
                        floor=float(cfg.pmt_alpha_floor),
                        ceil=float(cfg.pmt_alpha_ceil),
                        num_classes=int(cfg.num_classes),
                    ).unsqueeze(-1)
                    q = (1.0 - alpha_vec) * teacher_pc + alpha_vec * teacher_lp
                    parts["pmt_alpha_mean"] = float(alpha_vec.mean().item())
                else:
                    fixed_alpha = float(cfg.pmt_alpha_base)
                    q = (1.0 - fixed_alpha) * teacher_pc + fixed_alpha * teacher_lp
            elif teacher_prob is not None:
                q = teacher_prob
            if q is not None:
                q = q.clamp_min(1e-6)
                q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                if cfg.lambda_pmt_kd > 0:
                    temp = max(float(cfg.pmt_kd_temperature), 1e-6)
                    log_p = F.log_softmax(logits_clean / temp, dim=-1)
                    if cfg.kd_confidence_gate:
                        # Down-weight noisy soft targets: w_i = 1 - H(q_i)/log(K).
                        with torch.no_grad():
                            h_q = -(q * q.clamp_min(1e-6).log()).sum(dim=-1)
                            h_max_q = math.log(max(int(cfg.num_classes), 2))
                            w_kd_per = (1.0 - (h_q / h_max_q)).clamp(0.0, 1.0)
                        kl_per_kd = F.kl_div(
                            log_p, q, reduction="none").sum(dim=-1)
                        l_kd = ((w_kd_per * kl_per_kd).mean()
                                * (temp * temp))
                        parts["pmt_kd_gate_mean"] = float(w_kd_per.mean().item())
                    else:
                        l_kd = (F.kl_div(log_p, q, reduction="batchmean")
                                * (temp * temp))
                    w_kd = cfg.lambda_pmt_kd * _cosine_warmup(
                        ep - 1, cfg.warmup_lambda_epochs)
                    total = total + w_kd * l_kd
                    parts["pmt_kd"] = float(l_kd.item())
                if cfg.lambda_pmt_dkd > 0:
                    l_dkd = _probability_dkd_loss(
                        logits_clean, q, y,
                        temperature=float(cfg.pmt_kd_temperature),
                        alpha=float(cfg.pmt_dkd_alpha),
                        beta=float(cfg.pmt_dkd_beta),
                    )
                    w_dkd = cfg.lambda_pmt_dkd * _cosine_warmup(
                        ep - 1, cfg.warmup_lambda_epochs)
                    total = total + w_dkd * l_dkd
                    parts["pmt_dkd"] = float(l_dkd.item())

        # --- Module A: agreement-gated TailKD -------------------------------
        # Pull the student toward the LPTR-light teacher only where
        # LPTR-light is strictly more reliable than PC-SSTNet:
        #   higher posterior on the true class AND lower entropy.
        # Hard mask:  m_i = 1[p_L>p_PC] * 1[H(p_L)<H(p_PC)]
        # Soft mask:  m_i = sigmoid(a*(p_L-p_PC)) * sigmoid(b*(H(p_PC)-H(p_L)))
        if (cfg.lambda_tail_kd > 0
                and teacher_pc is not None and teacher_lp is not None):
            with torch.no_grad():
                p_pc_true = teacher_pc.gather(1, y.unsqueeze(1)).squeeze(1)
                p_lp_true = teacher_lp.gather(1, y.unsqueeze(1)).squeeze(1)
                h_pc = -(teacher_pc
                         * teacher_pc.clamp_min(1e-6).log()).sum(dim=-1)
                h_lp = -(teacher_lp
                         * teacher_lp.clamp_min(1e-6).log()).sum(dim=-1)
                if cfg.tail_kd_soft_mask:
                    a, b = float(cfg.tail_kd_a), float(cfg.tail_kd_b)
                    margin = float(cfg.tail_kd_margin)
                    gate = (torch.sigmoid(
                                a * (p_lp_true - p_pc_true - margin))
                            * torch.sigmoid(b * (h_pc - h_lp)))
                else:
                    gate = ((p_lp_true > p_pc_true + cfg.tail_kd_margin)
                            & (h_lp < h_pc)).float()
            gate_mass = gate.sum()
            if gate_mass.item() > 0:
                temp_t = max(float(cfg.pmt_kd_temperature), 1e-6)
                log_p_s = F.log_softmax(logits_clean / temp_t, dim=-1)
                t_lp = teacher_lp.clamp_min(1e-6)
                t_lp = t_lp / t_lp.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                kl_per = F.kl_div(log_p_s, t_lp, reduction="none").sum(dim=-1)
                l_tail_kd = ((gate * kl_per).sum()
                             / gate_mass.clamp_min(1.0)) * (temp_t * temp_t)
                w_tail_kd = cfg.lambda_tail_kd * _cosine_warmup(
                    ep - 1, cfg.warmup_lambda_epochs)
                total = total + w_tail_kd * l_tail_kd
                parts["tail_kd"] = float(l_tail_kd.item())
                parts["tail_kd_gate"] = float(gate.mean().item())

        # --- Module D: confidence-gated MeanKD trust anchor -----------------
        # When the PC-SSTNet teacher is confident (low entropy) on a sample,
        # pull the student toward its prediction.  This protects average risk
        # while the tail-side regularisers (TailKD, CBCE) pull elsewhere.
        if cfg.lambda_mean_kd > 0 and teacher_pc is not None:
            with torch.no_grad():
                h_pc_g = -(teacher_pc
                           * teacher_pc.clamp_min(1e-6).log()).sum(dim=-1)
                h_max = math.log(max(int(cfg.num_classes), 2))
                tau_d = float(cfg.mean_kd_entropy_tau)
                if float(cfg.mean_kd_gate_sharpness) > 0.0:
                    c_d = float(cfg.mean_kd_gate_sharpness)
                    gate_m = torch.sigmoid(
                        c_d * (tau_d - h_pc_g / h_max))
                else:
                    gate_m = (h_pc_g / h_max < tau_d).float()
            gm_mass = gate_m.sum()
            if gm_mass.item() > 0:
                temp_m = max(float(cfg.pmt_kd_temperature), 1e-6)
                log_p_m = F.log_softmax(logits_clean / temp_m, dim=-1)
                t_pc = teacher_pc.clamp_min(1e-6)
                t_pc = t_pc / t_pc.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                kl_per_m = F.kl_div(log_p_m, t_pc,
                                    reduction="none").sum(dim=-1)
                l_mean_kd = ((gate_m * kl_per_m).sum()
                             / gm_mass.clamp_min(1.0)) * (temp_m * temp_m)
                w_mean_kd = cfg.lambda_mean_kd * _cosine_warmup(
                    ep - 1, cfg.warmup_lambda_epochs)
                total = total + w_mean_kd * l_mean_kd
                parts["mean_kd"] = float(l_mean_kd.item())
                parts["mean_kd_gate"] = float(gate_m.mean().item())

        # --- transported pass -----------------------------------------------
        if cfg.enable_pc_sst:
            ema_vec_for_transport: Optional[Tensor] = None
            tracker = ctx.get("ema_tracker")
            if tracker is not None and cfg.hard_transport:
                ema_vec_for_transport = tracker.vector().to(x.device)

            x_t, info = model.transport(
                x, subj, ema_loss_per_subj=ema_vec_for_transport)
            h_t = model.features(x_t)
            logits_t = model.classifier(h_t)

            # Label-preserving transport risk.  PC-SST creates a
            # counterfactual subject style while preserving affect content, so
            # a small supervised term on the transported view makes the
            # invariance explicit.  Used by LPTR-light and the PMT student.
            if cfg.lambda_transport_cls > 0:
                l_tcls = loss_fn(logits_t, y)
                w_tcls = cfg.lambda_transport_cls * _cosine_warmup(
                    ep - 1, cfg.warmup_lambda_epochs)
                total = total + w_tcls * l_tcls
                parts["tcls"] = float(l_tcls.item())

            # Light class-balanced CE on the transported view (PMT-v3).
            # The fold-level inverse-sqrt class weights are injected via
            # the train context, so smoothing/normalisation stays consistent
            # across folds.  Intended as a small worst-subject macro-F1
            # corrector; recommended weight <= 0.1.
            if cfg.lambda_cbce_trans > 0:
                cls_w = ctx.get("cls_inv_sqrt_w")
                if cls_w is None:
                    cnt = torch.bincount(
                        y, minlength=int(cfg.num_classes)).float().clamp_min(1.0)
                    cls_w_local = cnt.rsqrt()
                    cls_w_local = cls_w_local / cls_w_local.mean().clamp_min(
                        1e-6)
                else:
                    cls_w_local = cls_w
                log_p_t = F.log_softmax(logits_t, dim=-1)
                nll_per = -log_p_t.gather(1, y.unsqueeze(1)).squeeze(1)
                w_per = cls_w_local[y]
                if float(cfg.cbce_focal_gamma) > 0.0:
                    with torch.no_grad():
                        p_y = (F.softmax(logits_t, dim=-1)
                               .gather(1, y.unsqueeze(1))
                               .squeeze(1)
                               .clamp(0.0, 1.0))
                        focal_w = (1.0 - p_y).pow(
                            float(cfg.cbce_focal_gamma))
                    l_cbce = (focal_w * w_per * nll_per).mean()
                    parts["cbce_focal_w_mean"] = float(focal_w.mean().item())
                else:
                    l_cbce = (w_per * nll_per).mean()
                w_cbce = cfg.lambda_cbce_trans * _cosine_warmup(
                    ep - 1, cfg.warmup_lambda_epochs)
                total = total + w_cbce * l_cbce
                parts["cbce_trans"] = float(l_cbce.item())

            # Subject-level worst-case + variance objective on the
            # *transported* per-sample loss.  Differentiable by
            # construction; EMA only chooses the tail subjects.
            if cfg.enable_sdro:
                per = loss_fn_none(logits_t, y)
                if tracker is not None:
                    if cfg.use_tail_aware and cfg.use_cvar:
                        l_subj = tail_aware_subject_loss(
                            per, subj, tracker,
                            alpha=cfg.cvar_alpha,
                            lambda_var=cfg.tail_lambda_var,
                        )
                    elif cfg.use_cvar:
                        l_subj = cvar_loss_with_ema(
                            per, subj, tracker, alpha=cfg.cvar_alpha)
                    else:
                        l_subj = dro_loss_with_ema(
                            per, subj, tracker, rho=cfg.sdro_rho)
                else:
                    per_subj = per_subject_mean(per, subj)
                    if cfg.use_tail_aware and cfg.use_cvar:
                        cv = subject_cvar(per_subj, alpha=cfg.cvar_alpha)
                        var = (per_subj.var(unbiased=False)
                               if per_subj.numel() >= 2
                               else per_subj.new_zeros(()))
                        l_subj = cv + cfg.tail_lambda_var * var
                    elif cfg.use_cvar:
                        l_subj = subject_cvar(per_subj, alpha=cfg.cvar_alpha)
                    else:
                        l_subj = subject_level_dro(per_subj, rho=cfg.sdro_rho)
                w_sdro = cfg.lambda_sdro * _cosine_warmup(
                    ep - 1, cfg.warmup_lambda_epochs)
                total = total + w_sdro * l_subj
                parts["sdro"] = float(l_subj.item())

            # Consistency between clean and transported features
            if cfg.enable_disentangle:
                l_cons = consistency_loss(h_clean, h_t,
                                          mode=cfg.consistency_mode)
                w_cons = cfg.lambda_cons * _cosine_warmup(
                    ep - 1, cfg.warmup_lambda_epochs)
                total = total + w_cons * l_cons
                parts["cons"] = float(l_cons.item())

                # Cross-subject supervised contrastive on (clean, transported)
                if cfg.use_supcon:
                    l_sup = cross_subject_supcon_loss(
                        h_clean, h_t, y, subj,
                        temperature=cfg.supcon_temperature,
                    )
                    w_sup = cfg.lambda_supcon * _cosine_warmup(
                        ep - 1, cfg.warmup_lambda_epochs)
                    total = total + w_sup * l_sup
                    parts["supcon"] = float(l_sup.item())

            # Soft-margin log-PSD preservation
            if cfg.enable_phy:
                phy_cfg = PhyLossConfig(
                    psd_weight=cfg.phy_psd_weight,
                    rpeak_weight=cfg.phy_rpeak_weight,
                    n_fft=cfg.phy_n_fft,
                    psd_margin=cfg.phy_margin,
                )
                l_phy = phy_loss(x, x_t, cfg.modalities, cfg.fs, phy_cfg)
                w_phy = cfg.lambda_phy * _cosine_warmup(
                    ep - 1, cfg.warmup_lambda_epochs)
                total = total + w_phy * l_phy
                parts["phy"] = float(l_phy.item())

        # --- subject independence on h_clean --------------------------------
        if cfg.enable_disentangle and model.train_subj_ids.numel() >= 2:
            local = map_global_to_local(subj, model.train_subj_ids)
            n_train = int(model.train_subj_ids.numel())
            if cfg.use_chsic:
                w_h = cfg.lambda_hsic * _cosine_warmup(
                    ep - 1, cfg.grl_warmup_epochs)
                l_h = class_conditional_hsic_loss(
                    h_clean, local, y, n_train, int(cfg.num_classes),
                )
                total = total + w_h * l_h
                parts["chsic"] = float(l_h.item())
            elif cfg.use_hsic:
                w_h = cfg.lambda_hsic * _cosine_warmup(
                    ep - 1, cfg.grl_warmup_epochs)
                l_h = hsic_subject_loss(h_clean, local, n_train)
                total = total + w_h * l_h
                parts["hsic"] = float(l_h.item())
            else:
                grl_lambda = cfg.lambda_adv * _cosine_warmup(
                    ep - 1, cfg.grl_warmup_epochs)
                model.grl.set_lambd(grl_lambda)
                valid = local >= 0
                if valid.any():
                    h_rev = model.grl(h_clean[valid])
                    logits_d = model.discriminator(h_rev)
                    l_adv = F.cross_entropy(logits_d, local[valid])
                    total = total + l_adv
                    parts["adv"] = float(l_adv.item())

        return total, parts

    return step
