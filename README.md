# WearMTD

**WearMTD**: Mean–Tail Distillation under Double-Out Cross-Fitting (DOCD) for zero-calibration wearable recognition.

Paper (Sensors manuscript): `paper/2.0/sensors/`

## Code availability

This repository hosts the reference implementation and evaluation pipeline accompanying the manuscript:

https://github.com/xkk9866/wearMTD

## Layout

| Path | Description |
|------|-------------|
| `src/` | Models, training, metrics, DOCD helpers |
| `experiments/` | Training / ablation entry points |
| `scripts/` | Aggregation, significance, plotting utilities |
| `configs/` | Run configurations |
| `paper/2.0/sensors/` | MDPI Sensors LaTeX manuscript + figures |
| `requirements.txt` | Python dependencies |

## Quick start

```bash
pip install -r requirements.txt
# See experiments/ and scripts/ for LOSO / DOCD runners.
```

Public benchmarks used in the paper: WESAD, CASE, SWELL-HRV, AffectiveROAD (obtain from original publishers).

## Citation

Please cite the Sensors manuscript when using this code.
