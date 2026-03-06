"""
SVCCA Visualization: gt_probe vs output_probe representational alignment
========================================================================
Reads the CSV produced by svcca_probe_comparison.py and generates four plots:

  1. Heatmap  — SVCCA score per (model × dataset) cell, one file per probe type
  2. Bar chart — mean SVCCA ± std by probe type (all seeds)
  3. Scatter   — layer-gap |gt_layer − out_layer| vs. SVCCA score (coloured by probe type)
  4. Per-model bar — one file per model with mean SVCCA by probe type

Usage:
    python visualization/plot_svcca.py --csv svcca_results.csv --out_dir figures/svcca
    python visualization/plot_svcca.py --csv svcca_all_seeds.csv --out_dir figures/svcca
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns


# ── aesthetics ────────────────────────────────────────────────────────────────
PROBE_ORDER = ["linear", "logistic", "mlp", "circular"]
PROBE_LABELS = {
    "linear":   "Linear (Ridge)",
    "logistic": "Logistic",
    "mlp":      "MLP",
    "circular": "Circular",
}
MODEL_SHORT = {
    "Qwen3-VL-2B-Instruct": "Qwen3-2B",
    "Qwen3-VL-8B-Instruct": "Qwen3-8B",
    "InternVL2-4B":         "InternVL2-4B",
}
DATASET_SHORT = {
    "diff_col_diff_shape": "diff-col\ndiff-shape",
    "sing_col_diff_shape": "sing-col\ndiff-shape",
    "sing_col_sing_shape": "sing-col\nsing-shape",
}
PROBE_COLORS = {
    "linear":   "#4C72B0",
    "logistic": "#DD8452",
    "mlp":      "#55A868",
    "circular": "#C44E52",
}
INTERPRETATION_BANDS = [
    (0.8, 1.0, "#c6efce", "HIGH (same subspace)"),
    (0.5, 0.8, "#ffeb9c", "MODERATE"),
    (0.2, 0.5, "#ffc7ce", "LOW"),
    (0.0, 0.2, "#e0b0b0", "VERY LOW"),
]

sns.set_theme(style="whitegrid", font_scale=1.1)


# ── helpers ───────────────────────────────────────────────────────────────────

def load_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["model_short"] = df["model"].map(MODEL_SHORT).fillna(df["model"])
    df["dataset_short"] = df["dataset"].map(DATASET_SHORT).fillna(df["dataset"])
    df["probe_label"] = df["probe_type"].map(PROBE_LABELS).fillna(df["probe_type"])
    df["layer_gap"] = (df["gt_layer"] - df["out_layer"]).abs()
    # Keep only weight_svcca; drop rows where it's nan
    df = df.dropna(subset=["weight_svcca"])
    return df


def add_interpretation_bands(ax, horizontal=True):
    """Add coloured background bands for score interpretation."""
    for lo, hi, color, _ in INTERPRETATION_BANDS:
        if horizontal:
            ax.axhspan(lo, hi, color=color, alpha=0.25, zorder=0)
        else:
            ax.axvspan(lo, hi, color=color, alpha=0.25, zorder=0)


def save(fig, out_dir: Path, name: str):
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


def model_slug(name: str) -> str:
    """Filesystem-safe slug for model-specific output filenames."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()


# ── Plot 1: Heatmap per probe type ────────────────────────────────────────────

def plot_heatmap(df: pd.DataFrame, out_dir: Path):
    """One heatmap file per probe type showing model × dataset SVCCA scores."""
    probes = [p for p in PROBE_ORDER if p in df["probe_type"].unique()]
    for pt in probes:
        sub = df[df["probe_type"] == pt]
        # Mean across seeds
        pivot = sub.pivot_table(
            index="model_short", columns="dataset_short",
            values="weight_svcca", aggfunc="mean"
        )
        # Reorder models consistently
        model_order = [MODEL_SHORT[m] for m in
                       ["Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct", "InternVL2-4B"]
                       if MODEL_SHORT[m] in pivot.index]
        pivot = pivot.reindex(model_order)

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            pivot,
            ax=ax,
            vmin=0, vmax=1,
            annot=True, fmt=".2f",
            cmap="RdYlGn",
            linewidths=0.5,
            linecolor="white",
            cbar=True,
        )
        ax.set_title(PROBE_LABELS.get(pt, pt), fontweight="bold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Model")
        ax.tick_params(axis="x", rotation=0)

        save(fig, out_dir, f"svcca_heatmap_{pt}.pdf")


# ── Plot 2: Bar chart by probe type ───────────────────────────────────────────

def plot_probe_bar(df: pd.DataFrame, out_dir: Path):
    """Mean ± std SVCCA per probe type."""
    stats = (
        df.groupby("probe_type")["weight_svcca"]
        .agg(["mean", "std", "count"])
        .reindex([p for p in PROBE_ORDER if p in df["probe_type"].unique()])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    add_interpretation_bands(ax, horizontal=True)

    bars = ax.bar(
        [PROBE_LABELS.get(p, p) for p in stats["probe_type"]],
        stats["mean"],
        yerr=stats["std"],
        capsize=5,
        color=[PROBE_COLORS[p] for p in stats["probe_type"]],
        edgecolor="white",
        linewidth=0.8,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
        zorder=3,
    )

    # Add value labels
    for bar, mean_val in zip(bars, stats["mean"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean_val + 0.02,
            f"{mean_val:.3f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean SVCCA Similarity")
    ax.set_xlabel("Probe Type")
    ax.set_title("gt_probe vs output_probe: Representational Alignment by Probe Type",
                 fontsize=11, pad=10)

    # Legend bands
    band_patches = [
        mpatches.Patch(color=color, alpha=0.5, label=label)
        for _, _, color, label in INTERPRETATION_BANDS
    ]
    ax.legend(handles=band_patches, loc="upper right", fontsize=8,
              title="Interpretation", title_fontsize=8)

    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    sns.despine(left=True)
    save(fig, out_dir, "svcca_by_probe_type.pdf")


# ── Plot 3: Scatter — layer gap vs SVCCA ─────────────────────────────────────

def plot_layer_gap_scatter(df: pd.DataFrame, out_dir: Path):
    """Does a larger layer gap between gt and output probes predict lower SVCCA?"""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    add_interpretation_bands(ax, horizontal=True)

    for pt in PROBE_ORDER:
        sub = df[df["probe_type"] == pt]
        if sub.empty:
            continue
        ax.scatter(
            sub["layer_gap"], sub["weight_svcca"],
            label=PROBE_LABELS.get(pt, pt),
            color=PROBE_COLORS[pt],
            s=60, alpha=0.75, edgecolors="white", linewidth=0.5,
            zorder=3,
        )

    # Pearson r
    x_all = df["layer_gap"].values
    y_all = df["weight_svcca"].values
    r = float(np.corrcoef(x_all, y_all)[0, 1])
    ax.text(0.97, 0.97, f"r = {r:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    ax.set_xlabel("Layer Gap  |gt_layer − out_layer|")
    ax.set_ylabel("SVCCA Similarity")
    ax.set_title("Layer Gap vs. Representational Alignment", fontsize=11, pad=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="upper right")
    sns.despine(left=True)
    save(fig, out_dir, "svcca_layer_gap_scatter.pdf")


# ── Plot 4: Per-model bars (one figure per model) ────────────────────────────

def plot_per_model_bars(df: pd.DataFrame, out_dir: Path):
    """Save one bar chart per model: mean SVCCA ± std by probe type."""
    canonical_order = ["Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct", "InternVL2-4B"]
    models = [m for m in canonical_order if m in df["model"].unique()]
    models.extend([m for m in sorted(df["model"].unique()) if m not in models])
    probes = [p for p in PROBE_ORDER if p in df["probe_type"].unique()]

    for model in models:
        sub_m = df[df["model"] == model]
        model_label = MODEL_SHORT.get(model, model)

        means = []
        stds = []
        labels = []
        colors = []
        for pt in probes:
            vals = sub_m[sub_m["probe_type"] == pt]["weight_svcca"]
            means.append(vals.mean() if len(vals) > 0 else 0.0)
            stds.append(vals.std() if len(vals) > 1 else 0.0)
            labels.append(PROBE_LABELS.get(pt, pt))
            colors.append(PROBE_COLORS[pt])

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        add_interpretation_bands(ax, horizontal=True)

        x = np.arange(len(labels))
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=4,
            color=colors,
            edgecolor="white",
            error_kw={"elinewidth": 1.2, "ecolor": "black"},
            zorder=3,
        )

        for bar, mean_val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean_val + 0.02,
                f"{mean_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Mean SVCCA Similarity")
        ax.set_xlabel("Probe Type")
        ax.set_title(
            "gt_probe vs output_probe",
            fontsize=11,
            pad=10,
        )
        ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        sns.despine(left=True)

        save(fig, out_dir, f"svcca_per_model_{model_slug(model)}.pdf")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Plot SVCCA results from CSV")
    parser.add_argument(
        "--csv", type=str, default="/tmp/svcca_results.csv",
        help="Path to svcca_results CSV (output of svcca_probe_comparison.py)"
    )
    parser.add_argument(
        "--out_dir", type=str, default="/workspace/Ahmed/arithmetic-error-probing/analysis_tmp/paper_analysis/plots",
        help="Directory to save plots (created if absent)"
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"[ERROR] CSV not found: {csv_path}")
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading: {csv_path}")
    df = load_csv(str(csv_path))
    print(f"  {len(df)} rows, probe types: {sorted(df['probe_type'].unique())}")
    print(f"  Models:   {sorted(df['model'].unique())}")
    print(f"  Datasets: {sorted(df['dataset'].unique())}")
    print()

    print("Generating plots...")
    plot_heatmap(df, out_dir)
    plot_probe_bar(df, out_dir)
    plot_layer_gap_scatter(df, out_dir)
    plot_per_model_bars(df, out_dir)

    print(f"\nAll plots saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
