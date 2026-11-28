"""Draw the summary figures from the aggregated result tables.

Reads results/evidence/*.csv and writes PNG and PDF figures to results/figures.

Run: python -m smallgroup.pipeline.make_figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from smallgroup.paths import RESULTS  # noqa: E402

BLUE = "#1F4E79"
ORANGE = "#C47B2B"
GRAY = "#6B7280"
DATASETS = [("ASSISTments2012_2013", "ASSISTments"), ("KDD2015", "KDD Cup 2015"), ("OULAD", "OULAD")]


def one(frame: pd.DataFrame, **kw) -> pd.Series:
    hit = frame
    for key, value in kw.items():
        hit = hit[hit[key] == value]
    if len(hit) != 1:
        raise SystemExit(f"expected one row for {kw}, found {len(hit)}")
    return hit.iloc[0]


def save(fig, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def headline(primary, enriched, folder):
    assist = one(primary, dataset="ASSISTments2012_2013")
    kdd = one(primary, dataset="KDD2015")
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4))
    ax = axes[0]
    ax.bar(["Visibility\ngap", "Answerable\nshare gap"], [assist.mean_delta_V, assist.mean_delta_A], color=[BLUE, ORANGE])
    ax.set_ylim(0, 0.12)
    ax.set_title("A  ASSISTments gaps")
    ax.set_ylabel("Cell-first minus margin-first")
    ax = axes[1]
    ax.bar(["Margin-first", "Cell-first"], [kdd.mean_V_margin, kdd.mean_V_cell], color=[BLUE, ORANGE])
    ax.set_ylim(0.90, 1.005)
    ax.set_title("B  KDD courses")
    ax.set_ylabel("Visibility")
    ax = axes[2]
    vis = enriched[enriched.block == "visibility"]
    families = ["T1", "T2", "T3"]
    x = np.arange(len(families))
    w = 0.34
    margin = [one(vis, family=f, policy="margin_first").mean_visibility for f in families]
    cell = [one(vis, family=f, policy="cell_first").mean_visibility for f in families]
    ax.bar(x - w / 2, margin, w, color=BLUE, label="Margin-first")
    ax.bar(x + w / 2, cell, w, color=ORANGE, label="Cell-first")
    ax.set_xticks(x, families)
    ax.set_ylim(0, 1.25)
    ax.set_title("C  OULAD report families")
    ax.set_ylabel("Visibility")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, folder, "headline_gaps")


def grain(grain_table, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.3), sharey=True)
    for ax, (key, label) in zip(axes, DATASETS[:2]):
        sub = grain_table[grain_table.dataset == key].sort_values("grain")
        x = np.arange(len(sub))
        w = 0.26
        ax.bar(x - w, sub.mean_A_margin, w, label="Answerable", color=BLUE)
        ax.bar(x, sub.mean_P_margin, w, label="Partially answerable", color=ORANGE)
        ax.bar(x + w, sub.mean_U_margin, w, label="Unanswerable", color=GRAY)
        ax.set_xticks(x, [f"{g} wk" for g in sub.grain])
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{label}, k = 10")
    axes[0].set_ylabel("Mean share of series, margin-first")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, folder, "time_grain")


def threshold(thresh, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.3))
    for key, label in DATASETS[:2]:
        sub = thresh[thresh.dataset == key].sort_values("k")
        axes[0].plot(sub.k, sub.mean_V_margin, marker="o", label=f"{label} margin-first")
        axes[0].plot(sub.k, sub.mean_V_cell, marker="s", linestyle="--", label=f"{label} cell-first")
        axes[1].plot(sub.k, sub.mean_A_margin, marker="o", label=f"{label} margin-first")
        axes[1].plot(sub.k, sub.mean_A_cell, marker="s", linestyle="--", label=f"{label} cell-first")
    axes[0].set_title("Visibility versus threshold")
    axes[1].set_title("Answerable share versus threshold")
    for ax in axes:
        ax.set_xlabel("Contributor threshold k")
        ax.set_xticks(sorted(thresh.k.unique()))
        ax.set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, folder, "threshold_sensitivity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=RESULTS / "evidence")
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })
    primary = pd.read_csv(args.evidence / "PRIMARY_EVIDENCE.csv")
    thresh = pd.read_csv(args.evidence / "THRESHOLD_SENSITIVITY.csv")
    grains = pd.read_csv(args.evidence / "TIME_GRAIN_SENSITIVITY.csv")
    enriched = pd.read_csv(args.evidence / "OULAD_ENRICHED_EVIDENCE.csv")
    headline(primary, enriched, args.out)
    grain(grains, args.out)
    threshold(thresh, args.out)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
