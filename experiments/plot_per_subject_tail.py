"""Generate the per-subject double-out tail plot used as Figure 2.

Reads per-subject AccW from the seed-0 leakage-controlled double-out
summary and renders a publication-quality grouped bar chart (subjects
sorted by WearMTD AccW) comparing WearMTD against the MTD baseline.

The figure is column-spanning (7 inches wide) and uses a serif typeface
that matches the acmart sigconf body font.  No embedded chart title is
drawn; the LaTeX caption supplies the description.

Usage::

    python experiments/plot_per_subject_tail.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "doubleout_15fold_seed0_summary.json"
OUT_PNG = ROOT / "paper" / "iswc" / "algo_note" / "fig2_per_subject_tail.png"
OUT_PDF = OUT_PNG.with_suffix(".pdf")

WESAD_SUBJECTS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10",
                  "S11", "S13", "S14", "S15", "S16", "S17"]


def load_per_subject(summary, model):
    rows = summary.get("per_subject", {}).get(model, [])
    if not rows:
        return None
    by_fold = {r["fold"]: float(r["AccW"]) for r in rows}
    return [by_fold.get(i, np.nan) for i in range(15)]


def main():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    wmtd = load_per_subject(summary, "pcsst_pmt_v2")
    mtd = load_per_subject(summary, "pcsst_pmt_student")
    if wmtd is None or mtd is None:
        raise SystemExit("seed-0 WMTD/MTD per-subject data missing")

    order = np.argsort(wmtd)
    subjects_sorted = [WESAD_SUBJECTS[i] for i in order]
    wmtd_sorted = np.array([wmtd[i] for i in order])
    mtd_sorted = np.array([mtd[i] for i in order])

    mu_w = float(np.nanmean(wmtd))
    mu_m = float(np.nanmean(mtd))
    wacc_w = float(np.nanmin(wmtd))
    wacc_m = float(np.nanmin(mtd))
    delta = wmtd_sorted - mtd_sorted

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    color_w = "#1f4e79"
    color_m = "#c66b00"

    fig, ax = plt.subplots(figsize=(7.0, 2.55))
    width = 0.42
    x = np.arange(15)
    bars_m = ax.bar(x - width / 2, mtd_sorted * 100, width=width,
                    color=color_m, edgecolor="black", linewidth=0.35,
                    label="MTD baseline")
    bars_w = ax.bar(x + width / 2, wmtd_sorted * 100, width=width,
                    color=color_w, edgecolor="black", linewidth=0.35,
                    label="WearMTD")

    ax.axhline(mu_m * 100, color=color_m, linestyle=(0, (4, 3)),
               linewidth=0.9, alpha=0.85)
    ax.axhline(mu_w * 100, color=color_w, linestyle=(0, (4, 3)),
               linewidth=0.9, alpha=0.85)

    ax.text(14.7, mu_m * 100 - 1.5, f"MTD mean {mu_m * 100:.1f}",
            ha="right", va="top", fontsize=7.2, color=color_m)
    ax.text(14.7, mu_w * 100 + 1.5, f"WearMTD mean {mu_w * 100:.1f}",
            ha="right", va="bottom", fontsize=7.2, color=color_w)

    tail_n = 3
    ax.axvspan(-0.5, tail_n - 0.5, color="#f0e8db", alpha=0.55, zorder=0)
    ax.text((tail_n - 1) / 2.0, 102.5, "tail (worst-3)",
            ha="center", va="bottom", fontsize=7.2, color="#7a5a1f")

    for xi, d in enumerate(delta):
        if abs(d) < 0.005:
            continue
        sign = "+" if d > 0 else ""
        col = color_w if d > 0 else color_m
        ax.annotate(f"{sign}{d * 100:.0f}", xy=(xi, max(wmtd_sorted[xi],
                    mtd_sorted[xi]) * 100 + 0.6),
                    ha="center", va="bottom", fontsize=6.4, color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(subjects_sorted)
    ax.set_xlabel("WESAD subject (ascending WearMTD AccW)")
    ax.set_ylabel("Per-subject AccW (3-class, %)")
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(-0.7, 14.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.55, zorder=0)

    leg = ax.legend(loc="lower right", frameon=True, framealpha=0.95,
                    fancybox=False, edgecolor="0.7", borderpad=0.4,
                    handlelength=1.3, ncol=2)
    leg.get_frame().set_linewidth(0.4)

    plt.tight_layout(pad=0.4)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PNG, dpi=300)
    plt.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    plt.close()
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
    print(f"Saved {OUT_PDF}")
    print(f"  WearMTD mean = {mu_w * 100:.2f}, WAcc = {wacc_w * 100:.2f}")
    print(f"  MTD     mean = {mu_m * 100:.2f}, WAcc = {wacc_m * 100:.2f}")
    print(f"  tail-3 lift  = {(wmtd_sorted[:3] - mtd_sorted[:3]).mean() * 100:+.2f} pp")


if __name__ == "__main__":
    main()
