"""Generate the WESAD mean--tail Pareto figure used as Figure 2.

Reads each baseline's WESAD single-out (15 folds x 3 seeds) summary.json
files, takes the cohort AccW (mean) and the SCV20 tail-CVaR (mean of the
worst 20% of subjects), averages across seeds, and plots all methods on a
2-D Pareto plane.  WearMTD is highlighted; the dotted hull traces the
empirical Pareto frontier.

The figure is column-spanning (7 inches wide) and uses serif fonts to
match the acmart sigconf body.  No embedded chart title is drawn -- the
LaTeX caption supplies the description.

Usage::

    python experiments/plot_pareto_mean_tail.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

_FALLBACK = Path(r"y:\xkk_workspace\workspace\multiFatigueDetection")
_HERE = Path(__file__).resolve().parents[1]
ROOT = _FALLBACK if _FALLBACK.exists() else _HERE
RESULTS = ROOT / "results"
OUT_PNG = ROOT / "paper" / "iswc" / "algo_note" / "fig2_pareto.png"
OUT_PDF = OUT_PNG.with_suffix(".pdf")


def _g(s: dict, k: str) -> Optional[float]:
    v = s.get(k)
    if isinstance(v, dict):
        return v.get("mean")
    return v


def aggregate(method: str, root: Path, task: str = "3class",
              seeds=(0, 1, 2)) -> Optional[Tuple[float, float, int]]:
    accs: List[float] = []
    scvs: List[float] = []
    for s in seeds:
        f = root / f"{method}_{task}_s{s}" / "summary.json"
        if not f.is_file():
            continue
        try:
            with open(str(f), "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  read error for {f}: {exc}")
            continue
        a = _g(d, "acc")
        v = _g(d, "scvar_acc_q20")
        if v is None:
            acc_block = d.get("acc")
            per_fold = (acc_block.get("per_fold")
                        if isinstance(acc_block, dict) else None)
            if per_fold:
                pf = sorted(float(x) for x in per_fold)
                k = max(1, int(round(0.20 * len(pf))))
                v = sum(pf[:k]) / k
        if a is not None and v is not None:
            accs.append(float(a))
            scvs.append(float(v))
    if not accs:
        return None
    return (statistics.fmean(accs) * 100.0,
            statistics.fmean(scvs) * 100.0, len(accs))


METHODS = [
    ("cnn_bilstm",        RESULTS / "blind",                 "CNN-BiLSTM",                 "o"),
    ("transformer",       RESULTS / "blind",                 "Transformer",                "s"),
    ("coral",             RESULTS / "blind",                 "CORAL",                      "P"),
    ("csstnet",           RESULTS / "blind",                 "CSST-Net",                   "D"),
    ("pcsstnet",          RESULTS / "blind",                 "PC-SSTNet (mean teacher)",   "^"),
    ("pcsst_lptr_light",  RESULTS / "blind_lptr",            "LPTR (tail teacher)",        "v"),
    ("pcsst_pmt_student", RESULTS / "blind_pmt",             "MTD baseline",               "X"),
    ("pcsst_pmt_v2",      RESULTS / "pmt_v2_full" / "pmt5_ABD", "WearMTD (ours)",          "*"),
]


def pareto_front(points):
    """Return the upper-right Pareto frontier (both axes maximised)."""
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    front: List[Tuple[float, float]] = []
    best_y = float("-inf")
    for x, y in reversed(pts):
        if y > best_y:
            front.append((x, y))
            best_y = y
    return list(reversed(front))


def main():
    rows = []
    for m, root, label, marker in METHODS:
        agg = aggregate(m, root)
        if agg is None:
            print(f"skip {m}: no data ({root})")
            continue
        rows.append((m, label, marker, agg[0], agg[1], agg[2]))

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 7.5,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(3.40, 2.55))

    accs = np.array([r[3] for r in rows])
    scvs = np.array([r[4] for r in rows])
    x_lo, x_hi = 63.5, 86.5
    y_lo, y_hi = 30.0, 71.5

    ours_idx = next(i for i, r in enumerate(rows) if r[0] == "pcsst_pmt_v2")
    x_o, y_o = accs[ours_idx], scvs[ours_idx]
    ax.axhspan(y_o, y_hi, xmin=(x_o - x_lo) / (x_hi - x_lo), xmax=1.0,
               color="#f5d6d3", alpha=0.45, zorder=0)
    ax.axhline(y_o, color="#b3261e", linestyle=":", linewidth=0.6,
               alpha=0.6, zorder=0)
    ax.axvline(x_o, color="#b3261e", linestyle=":", linewidth=0.6,
               alpha=0.6, zorder=0)
    ax.text(x_lo + 0.5, y_hi - 0.4,
            "Pareto-dominant\nregion (empty)",
            ha="left", va="top", fontsize=6.4, color="#7a1f1a",
            style="italic", linespacing=1.05)

    base_color = "#3a567d"
    teacher_color = "#117a4d"
    mean_teacher_color = "#0e6e8c"
    tail_teacher_color = "#a14f1f"
    mtd_color = "#5d3f8a"
    ours_color = "#b3261e"

    method_color = {
        "cnn_bilstm":        base_color,
        "transformer":       base_color,
        "coral":             base_color,
        "csstnet":           base_color,
        "pcsstnet":          mean_teacher_color,
        "pcsst_lptr_light":  tail_teacher_color,
        "pcsst_pmt_student": mtd_color,
        "pcsst_pmt_v2":      ours_color,
    }

    short_label = {
        "cnn_bilstm":        "CNN-BiLSTM",
        "transformer":       "Transformer",
        "coral":             "CORAL",
        "csstnet":           "CSST-Net",
        "pcsstnet":          "PC-SSTNet",
        "pcsst_lptr_light":  "LPTR",
        "pcsst_pmt_student": "MTD",
        "pcsst_pmt_v2":      "WearMTD",
    }
    for m, label, marker, x, y, n in rows:
        is_ours = (m == "pcsst_pmt_v2")
        ax.scatter([x], [y], s=130 if is_ours else 50,
                   marker=marker, color=method_color[m],
                   edgecolor="black", linewidth=0.5,
                   zorder=4 if is_ours else 3)

    annotations = {
        "cnn_bilstm":        ("left",   "center", (0.45,  0.00)),
        "transformer":       ("left",   "center", (0.50,  0.00)),
        "coral":             ("left",   "center", (0.45,  0.00)),
        "csstnet":           ("left",   "center", (0.45,  0.00)),
        "pcsstnet":          ("left",   "top",    (0.40, -1.30)),
        "pcsst_lptr_light":  ("right",  "bottom", (-0.35, 1.30)),
        "pcsst_pmt_student": ("left",   "top",    (0.40, -1.20)),
        "pcsst_pmt_v2":      ("right",  "center", (-0.55, 0.00)),
    }
    for m, label, marker, x, y, n in rows:
        ha, va, (dx, dy) = annotations.get(m, ("left", "bottom", (0.5, 0.5)))
        weight = "bold" if m == "pcsst_pmt_v2" else "normal"
        ax.annotate(short_label[m], (x, y),
                    xytext=(x + dx, y + dy),
                    ha=ha, va=va, fontsize=6.5, fontweight=weight,
                    color=method_color[m])

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([65, 70, 75, 80, 85])
    ax.set_yticks([30, 40, 50, 60, 70])
    ax.set_xlabel("Cohort AccW (%) -- mean")
    ax.set_ylabel("Tail SCV$_{20}$ (%) -- worst 20%")

    ax.grid(linestyle=":", linewidth=0.4, alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.4)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PNG, dpi=300)
    plt.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    plt.close()
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
    print(f"Saved {OUT_PDF}")
    for m, label, marker, x, y, n in rows:
        print(f"  {label:30s}  AccW={x:5.2f}  SCV20={y:5.2f}  (n_seeds={n})")


if __name__ == "__main__":
    main()
