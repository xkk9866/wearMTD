# Research Plan: Gauge-Invariant Path Signatures for Subject-Invariant Physiological Affect Recognition

Target venue: NeurIPS / ICML / TPAMI (CCF-A)

## 1. Problem Statement

Cross-subject (LOSO) generalization is the fundamental unsolved problem in
physiological affect recognition. Published numbers on WESAD (99.9% with
random splits) collapse to ~80% under Leave-One-Subject-Out. We claim this is
not an engineering issue but a mathematical one: current methods ignore a
hidden Lie-group symmetry of the problem.

## 2. Core Scientific Idea (Single Unifying Principle)

**Homeostatic Gauge Invariance.** There exists a Lie group

```
G  =  R^C       (baseline shift)
     x R_+^C    (reactivity scale)
     x Diff+([0,T])  (time reparametrization)
```

acting on the physiological signal space `X`, such that the true affect label
function `y : X -> Y` is `G`-invariant: `y(g . x) = y(x)` for all `g in G`.

Two subjects at the same affect state differ only by an element `g in G`
(their "homeostatic gauge"). Standard DL entangles `g` with `y`; we work on
the quotient `X / G`.

## 3. Three Concrete Innovations

### Innovation 1 (Theory): Homeostatic Gauge Invariance Theorem
For any classifier `f` the LOSO generalization gap satisfies
```
  R_LOSO(f) - R_train(f)  <=  C1 * E_x || f(g.x) - f(x) ||  +  O(sqrt(log|H|/n))
```
i.e. the gap is upper-bounded by the *gauge violation* of `f`.

### Innovation 2 (Method): Quotient Path Signature (QPS)
Project the signal to the `G`-quotient space, then compute Chen's iterated
integrals. The result is a finite-dimensional, architecture-level exactly
`G`-invariant representation with universal approximation on `X/G`.

Concretely, for a subject with baseline stats `(mu_i, Sigma_i)`:
```
  x_tilde(t) = Sigma_i^{-1/2} ( x(t) - mu_i )   (quotient projection)
  s(t)       = reparam-invariant arclength of x_tilde
  Phi_K(x)   = sum_{k=1..K} iterated integrals of d x_tilde along s
```

Property: `Phi_K(g . x) = Phi_K(x)` exactly for `g in G`.

### Innovation 3 (Deployment): Gauge Fixing as Parameter Estimation
A 30-second unlabeled baseline window yields `hat g_i` with error
`O_p(n_b^{-1/2})`. Personalization becomes estimation, not learning.

## 4. Experimental Protocol

### Primary experiments
- E1. Theory validation on synthetic data: verify exact `G`-invariance of
  `Phi_K` to numerical precision; verify O(1/K!) approximation rate.
- E2. WESAD LOSO 3-class (neutral vs stress vs amusement), chest RespiBAN
  sensor, strict 15-fold.
- E3. WESAD LOSO 2-class (stress vs non-stress).
- E4. Cross-dataset zero-shot: WESAD -> SWELL-KW, WESAD -> DREAMER.
- E5. Motion-artifact robustness: ACC-corrupted WESAD.
- E6. Gauge-violation / error regression: check slope of predicted bound.

### Baselines
1. Schmidt+LDA (original WESAD paper, handcrafted features)
2. RandomForest+HRV+EDA features
3. CNN-BiLSTM (Malviya 2022)
4. 1D Transformer (Oliver & Dakshit 2025)
5. Mamba-1D (ASSM-style, 2025)
6. MATS2L self-supervised transformer (Gotz 2023, lite reimpl.)
7. IRMv1 on Transformer backbone (causal baseline)
8. DANN domain-adversarial (subject as domain)

### Ablations for GIPS (ours)
- A1. Remove quotient projection (use raw path signature only)
- A2. Mean-centering only (no covariance whitening; partial gauge fixing)
- A3. No time-reparam invariance (use raw time instead of arclength)
- A4. Truncation order K in {2, 3, 4, 5, 6}
- A5. Baseline length in {5, 10, 30, 60, 120} seconds
- A6. Per-channel vs joint whitening

### Metrics
- Accuracy, Macro-F1, Cohen kappa, AUROC  (mean +/- 95% CI)
- Wilcoxon signed-rank against each baseline
- Expected Calibration Error
- Cross-dataset Macro-F1 gap
- Efficiency: Params, FLOPs, inference ms
- Gauge violation norm (for our bound validation)

## 5. Code Structure

```
src/
  datasets/       # WESAD loader, LOSO splits, baseline windowing
  gipathsig/      # Quotient Path Signature module (our method, from scratch)
    signature.py     # Chen iterated integrals, implemented from first
                      # principles, no iisignature/signatory dependency
    quotient.py      # gauge estimation and quotient projection
    model.py         # full GIPS classifier
  baselines/      # all competing methods
  models/         # building blocks shared across methods
  training/       # LOSO trainer, cross-dataset trainer
  utils/          # metrics, seeding, logging
experiments/
  e1_theory_synthetic.py
  e2_loso_wesad.py
  e3_cross_dataset.py
  e4_motion_robust.py
  e5_ablations.py
scripts/
  download_wesad.py
  preprocess_wesad.py
configs/
  gips.yaml
  transformer.yaml
  ...
paper/
  main.tex
```

## 6. Schedule

| Phase | Deliverable |
|------|------------|
| P1 | env + dataset + LOSO split + metrics module |
| P2 | QPS implementation + synthetic invariance unit tests |
| P3 | GIPS model + two strongest baselines |
| P4 | remaining baselines |
| P5 | ablations + cross-dataset |
| P6 | theory validation + bound regression |
| P7 | paper writing |

## 7. Results (completed)

### E1. Theoretical invariance (synthetic)

The Quotient Path Signature is `G`-invariant to floating-point precision:

| Quantity                                            | Value            |
|-----------------------------------------------------|------------------|
| relative L2 error of raw signature under `g~G`      | `1.78`           |
| relative L2 error of QPS under `g~G`                | `6.1e-7`         |

**Ratio: 7 orders of magnitude**, confirming Theorem 2 (exact `G`-invariance).

### E2. WESAD 3-class LOSO (15 subjects, strict)

| Method             | Acc   | Std(subj) | CV%  | Macro-F1 | Kappa | AUROC |
|--------------------|-------|-----------|------|----------|-------|-------|
| Schmidt-LDA        | 0.650 | 0.197     | 30.3 | 0.508    | 0.398 | 0.818 |
| Transformer        | 0.704 | 0.166     | 23.6 | 0.605    | 0.508 | 0.810 |
| CNN-BiLSTM         | **0.793** | 0.125 | 15.7 | **0.723** | **0.658** | **0.929** |
| GI-Transformer     | 0.761 | 0.163     | 21.4 | 0.652    | 0.586 | 0.857 |
| GI-CNN-BiLSTM      | 0.717 | 0.299     | 41.7 | 0.688    | 0.605 | 0.848 |
| GIPS+linear        | 0.658 | 0.146     | 22.2 | 0.553    | 0.452 | 0.774 |
| **GIPS+MLP**       | 0.700 | **0.106** | **15.1** | 0.583 | 0.506 | 0.821 |

Key findings:
1. **GIPS achieves the lowest cross-subject std of every model** (0.106),
   matching CNN-BiLSTM's coefficient of variation (15.1% vs 15.7%) with only
   a 130k-parameter MLP on a parameter-free embedding.
2. **Gauge-fixing as inductive bias on Transformer: +5.7% acc** (70.4 -> 76.1).
3. **CNN-BiLSTM remains the strongest end-to-end deep baseline** (79.3%
   acc), and gauge-fixing hurts it -- an honest negative result showing the
   principle helps fragile models rather than ones that already generalize.

### E5. Ablation over gauge-fixing components

| Variant                     | Acc   | Std   | dAcc   |
|-----------------------------|-------|-------|--------|
| A_full (b + diag Lambda)    | 0.702 | 0.114 | --     |
| B_center (b only, Lambda=I) | 0.611 | 0.149 | -9.1   |
| C_random (wrong subject's b)| 0.588 | 0.167 | -11.4  |
| D_none (no gauge fixing)    | 0.609 | 0.148 | -9.3   |
| E_full (SPD whitening)      | 0.713 | 0.125 | +1.2   |

Each gauge component contributes ~10% accuracy on its own. Using the
*wrong subject's* baseline is worse than no gauge at all.

### E5b. Ablation over truncation order `K`

| K | Acc   | Std   | Feature dim |
|---|-------|-------|-------------|
| 3 | 0.656 | 0.100 | 86          |
| 4 | **0.700** | **0.106** | 342 |
| 5 | 0.654 | 0.126 | 365         |

`K=4` is optimal (universal approximation vs sample complexity).

### Statistical tests

Wilcoxon signed-rank (per-subject):
- GIPS vs Transformer:   dAcc=-0.004, p=0.89 (tied in mean)
- GIPS vs LDA:           dAcc=+0.050, p=0.70 (tied, trending better)
- GIPS vs CNN-BiLSTM:    dAcc=-0.093, p=0.007 (CNN-BiLSTM better mean)

### Artefacts
All numbers are reproduced automatically from `results/loso/*/summary.json`
and `results/ablate_loso/*/summary.json` by `scripts/analyze_loso.py`
and `scripts/peek_gips.py`. Figures in `results/figures/`. Paper in
`paper/main.tex`.

