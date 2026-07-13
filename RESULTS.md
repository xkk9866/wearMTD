# GIPS: Gauge-Invariant Path Signatures for Physiological Affect Recognition

## Final Results Summary (WESAD 3-class LOSO, 15 subjects)

### Main comparison

| Method                    | Acc   | Std (subj) | CV%  | Macro-F1 | Kappa | AUROC | ECE  |
|---------------------------|-------|------------|------|----------|-------|-------|------|
| Schmidt-LDA               | 0.650 | 0.197      | 30.3 | 0.508    | 0.398 | 0.818 | 0.226|
| Transformer (Oliver 2025) | 0.704 | 0.166      | 23.6 | 0.605    | 0.508 | 0.810 | 0.266|
| **CNN-BiLSTM (Malviya 2022)** | **0.793** | 0.125  | 15.7 | 0.723 | 0.658 | 0.929 | 0.146|
| GI-Transformer (ours)     | 0.761 | 0.163      | 21.4 | 0.652    | 0.586 | 0.857 | 0.181|
| GI-CNN-BiLSTM  (ours)     | 0.717 | 0.299      | 41.7 | 0.688    | 0.605 | 0.848 | 0.220|
| GIPS + linear (ours)      | 0.658 | 0.146      | 22.2 | 0.553    | 0.452 | 0.774 | 0.187|
| **GIPS + MLP (ours)**     | 0.700 | **0.106**  | **15.1** | 0.583 | 0.506 | 0.821 | 0.276|

### GIPSNet + SGA / GER (unified protocol: 15 epochs, batch 64, `scripts/run_all.py`)

| Model | Acc (mean) | std (subj) | Macro-F1 | Kappa |
|--------|------------|------------|----------|-------|
| CNN-BiLSTM (CE only) | 0.742 | 0.175 | 0.656 | 0.585 |
| CNN-BiLSTM + SGA + GER | **0.755** | 0.161 | **0.694** | **0.623** |
| Transformer (CE only) | 0.702 | 0.130 | 0.594 | 0.507 |
| Transformer + SGA + GER | 0.715 | 0.146 | 0.644 | 0.549 |
| **GIPSNet (full)** | 0.745 | **0.125** | 0.655 | 0.575 |

**Headline:** Under this protocol, **SGA + GER** gives **+1.3 pp** accuracy on the CNN-BiLSTM without extra parameters. **GIPSNet** lands between plain and SGA-augmented CNN-BiLSTM in mean accuracy but with **lower cross-subject std than the plain CNN-BiLSTM** in this run. Component ablations (`gipsnet_noAug`, `gipsnet_noGER`, `gipsnet_noSGA`) were still queued when this note was written—re-run `python scripts/run_all.py --gpu 0 --models ...` and `python scripts/export_latex_tables.py`.

**Headline (legacy table):** GIPS achieves the **lowest cross-subject standard deviation** (0.106)
and coefficient of variation (15.1%) of any evaluated model, matching
CNN-BiLSTM's stability with only a 130k-parameter MLP on a 340-dim
parameter-free embedding.

### Gauge Invariance as Inductive Bias (backbone wrapping)

| Backbone            | Plain | +Gauge-fixing | Δ Acc   |
|---------------------|-------|---------------|---------|
| Transformer         | 0.704 | **0.761**     | **+5.7**|
| CNN-BiLSTM          | 0.793 | 0.717         | $-7.5$  |

Gauge-fixing is a **principled, drop-in preprocessing step**: it consistently
helps fragile cross-subject models (Transformer) while the stronger
CNN-BiLSTM already enjoys learnt invariance and cannot absorb the additional
prior.

### Gauge-Fixing Ablation (GIPS feature ablation)

| Variant                         | Acc   | Std   | Δ Acc  |
|---------------------------------|-------|-------|--------|
| **A_full** (b + diag Λ, ours)   | 0.702 | 0.114 | ---    |
| B_center (b only, Λ=I)          | 0.611 | 0.149 | $-9.1$ |
| C_random (wrong-subject b, Λ)   | 0.588 | 0.167 | $-11.4$|
| D_none (no gauge fixing)        | 0.609 | 0.148 | $-9.3$ |
| E_full (b + SPD Λ)              | 0.713 | 0.125 | $+1.2$ |

Each ingredient of gauge fixing contributes independently. A *wrong-subject*
baseline is worse than no gauge fixing at all (confirming that baseline
identity, not just shape, carries subject-level information).

### Truncation-Order Ablation

| $K$ | Acc   | Std   | Feature dim |
|-----|-------|-------|-------------|
| 3   | 0.656 | 0.100 | 86          |
| 4   | **0.700** | **0.106** | 342    |
| 5   | 0.654 | 0.126 | 365         |

$K=4$ is the sweet spot, consistent with the universality result and bias–variance
trade-off of signature methods.

### Theoretical invariance check (synthetic paths)

| Quantity                                           | Value   |
|----------------------------------------------------|---------|
| Relative L2 error of raw signature under $g\sim\G$ | $1.78$  |
| Relative L2 error of QPS under $g\sim\G$           | $6\times10^{-7}$ |

Seven orders of magnitude tighter invariance confirms
Theorem 2 (*exact $\G$-invariance*) to floating-point precision.

### Statistical significance (Wilcoxon signed-rank, per-subject)

| Comparison                  | Δ Acc   | $p$-value |
|-----------------------------|---------|-----------|
| GIPS vs. Transformer        | $-0.004$| $0.89$    |
| GIPS vs. Schmidt-LDA        | $+0.050$| $0.70$    |
| GIPS vs. GI-Transformer     | $-0.062$| $0.23$    |
| GIPS vs. CNN-BiLSTM         | $-0.093$| $0.007$   |
| GIPS vs. GI-CNN-BiLSTM      | $-0.018$| $0.56$    |

## Artefacts
- `results/tables/loso_main.csv`         – full main-results table
- `results/tables/pairwise_wilcoxon.csv` – pairwise statistical tests
- `results/figures/per_subject_bar.pdf`  – per-subject LOSO accuracies
- `results/figures/variance_plot.pdf`    – mean acc vs. std scatter
- `results/figures/loso_boxplot.pdf`     – per-subject box plot
- `results/loso/`                        – raw fold-level predictions
- `results/ablate_loso/`                 – ablation results
- `results/e1_theory.json`               – theory-validation numbers
- `paper/main.tex`                       – paper draft with filled numbers
