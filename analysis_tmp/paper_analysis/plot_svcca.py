"""
Probe comparison visualization: gt_probe vs output_probe
=========================================================
Reads the CSV produced by svcca_probe_comparison.py and generates five plots:

  1. Heatmap — score per (model × dataset) cell, one file per probe type
  2. Bar chart — mean score ± sample SD by probe type (all seeds)
  3. Scatter — layer gap vs. score, coloured by probe type
  4. Per-model bar — one file per model with mean score by probe type
  5. Per-dataset grouped bar — one file per dataset with model-wise comparison by probe type

Usage:
    python analysis_tmp/paper_analysis/plot_svcca.py --csv analysis_tmp/paper_analysis/svcca_results.csv
    python analysis_tmp/paper_analysis/plot_svcca.py --csv analysis_tmp/paper_analysis/svcca_results.csv --out_dir analysis_tmp/paper_analysis/plots_svcca
    python analysis_tmp/paper_analysis/plot_svcca.py --csv analysis_tmp/paper_analysis/svcca_results.csv --metrics weight_svcca activ_svcca
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dataset_config import DATASET_LABELS, SUPPORTED_DATASETS, resolve_datasets

_SCRIPT_DIR = Path(__file__).resolve().parent


# ── aesthetics ────────────────────────────────────────────────────────────────
PROBE_ORDER = ["linear", "logistic", "mlp", "circular"]
PROBE_LABELS = {
    "linear":   "Lin",
    "logistic": "Log",
    "mlp":      "MLP",
    "circular": "Circ",
}
MODEL_SHORT = {
    "InternVL2-1B":         "IV2-1B",
    "Qwen3-VL-2B-Instruct": "Q3-2B",
    "InternVL2-4B":         "IV2-4B",
    "Qwen3-VL-8B-Instruct": "Q3-8B",
}
MODEL_ORDER = [
    "InternVL2-1B",
    "Qwen3-VL-2B-Instruct",
    "InternVL2-4B",
    "Qwen3-VL-8B-Instruct",
]
DATASET_SHORT = {
    **DATASET_LABELS,
}
PROBE_COLORS = {
    "linear":   "#4C72B0",
    "logistic": "#DD8452",
    "mlp":      "#55A868",
    "circular": "#C44E52",
}
METRIC_SPECS = {
    "weight_svcca": {"label": "Weight-subspace similarity", "slug": "weight"},
    "activ_svcca": {"label": "Activation-SVCCA", "slug": "activ"},
}
OUTPUT_FORMATS = ("pdf", "png")

sns.set_theme(style="whitegrid", font_scale=1.1)


# ── helpers ───────────────────────────────────────────────────────────────────

def load_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["model_short"] = df["model"].map(MODEL_SHORT).fillna(df["model"])
    df["dataset_short"] = df["dataset"].map(DATASET_SHORT).fillna(df["dataset"])
    df["probe_label"] = df["probe_type"].map(PROBE_LABELS).fillna(df["probe_type"])
    df["layer_gap"] = (df["gt_layer"] - df["out_layer"]).abs()
    return df



def save(fig, out_dir: Path, name: str):
    output_stem = Path(name).stem
    for output_format in OUTPUT_FORMATS:
        output_path = out_dir / f"{output_stem}.{output_format}"
        dpi = 180 if output_format == "png" else 150
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"  Saved: {output_path}")
    plt.close(fig)


def model_slug(name: str) -> str:
    """Filesystem-safe slug for model-specific output filenames."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()


def dataset_slug(name: str) -> str:
    """Filesystem-safe slug for dataset-specific output filenames."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()


def available_metrics(df: pd.DataFrame) -> list[str]:
    return [col for col in METRIC_SPECS if col in df.columns and df[col].notna().any()]


def metric_label(metric_col: str) -> str:
    return METRIC_SPECS[metric_col]["label"]

def dataset_scope_label(df: pd.DataFrame) -> str:
    """Describe the dataset scope directly in standalone figures."""
    labels = sorted(df["dataset_short"].dropna().unique().tolist())
    return labels[0] if len(labels) == 1 else "Selected datasets"



def metric_slug(metric_col: str) -> str:
    return METRIC_SPECS[metric_col]["slug"]


def probe_label_with_rank(
    df: pd.DataFrame, probe_type: str, metric_col: str, multiline: bool = False
) -> str:
    """Append the unique effective rank recorded for a probe family."""
    rank_col = "weight_svcca_k" if metric_col == "weight_svcca" else "activ_svcca_k"
    ranks = sorted(
        df.loc[df["probe_type"] == probe_type, rank_col]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    base = PROBE_LABELS.get(probe_type, probe_type)
    if len(ranks) == 1:
        separator = "\n" if multiline else " "
        return f"{base}{separator}(k={ranks[0]})"
    return base


def output_name(base: str, metric_col: str, multi_metric: bool) -> str:
    return f"{base}_{metric_slug(metric_col)}.pdf"


# ── Plot 1: Heatmap per probe type ────────────────────────────────────────────
def errorbar_upper_limit(means, stds) -> float:
    """Leave room for full symmetric SD bars, even when they exceed score bounds."""
    means_array = np.asarray(means, dtype=float)
    stds_array = np.nan_to_num(np.asarray(stds, dtype=float), nan=0.0)
    return max(1.05, float(np.max(means_array + stds_array)) + 0.05)



def plot_heatmap(df: pd.DataFrame, out_dir: Path, metric_col: str, multi_metric: bool):
    """One heatmap per probe type showing model-by-dataset scores."""
    df = df.dropna(subset=[metric_col])
    if df.empty:
        return
    probes = [p for p in PROBE_ORDER if p in df["probe_type"].unique()]
    for pt in probes:
        sub = df[df["probe_type"] == pt]
        # Mean across seeds
        pivot = sub.pivot_table(
            index="model_short", columns="dataset_short",
            values=metric_col, aggfunc="mean"
        )
        dataset_order = [DATASET_SHORT[d] for d in SUPPORTED_DATASETS if DATASET_SHORT[d] in pivot.columns]
        dataset_order.extend([d for d in pivot.columns if d not in dataset_order])
        # Reorder models consistently - include all models in pivot
        model_order = [MODEL_SHORT[m] for m in MODEL_ORDER if MODEL_SHORT[m] in pivot.index]
        # Add any remaining models not in MODEL_ORDER
        remaining = [m for m in pivot.index if m not in model_order]
        model_order.extend(sorted(remaining))
        pivot = pivot.reindex(model_order).reindex(columns=dataset_order)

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
        ax.set_title(f"{probe_label_with_rank(df, pt, metric_col)} | {metric_label(metric_col)}", fontweight="bold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Model")
        ax.tick_params(axis="x", rotation=0)

        save(fig, out_dir, output_name(f"svcca_heatmap_{pt}", metric_col, multi_metric))


# ── Plot 2: Bar chart by probe type ───────────────────────────────────────────

def plot_probe_bar(df: pd.DataFrame, out_dir: Path, metric_col: str, multi_metric: bool):
    """Mean and sample SD per probe type."""
    df = df.dropna(subset=[metric_col])
    if df.empty:
        return
    stats = (
        df.groupby("probe_type")[metric_col]
        .agg(["mean", "std", "count"])
        .reindex([p for p in PROBE_ORDER if p in df["probe_type"].unique()])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    bars = ax.bar(
        [probe_label_with_rank(df, p, metric_col, multiline=True) for p in stats["probe_type"]],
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

    ax.set_ylim(0, errorbar_upper_limit(stats["mean"], stats["std"]))
    ax.set_ylabel(f"Mean {metric_label(metric_col)}")
    ax.set_xlabel("Probe Type")
    ax.set_title(
        "gt_probe vs output_probe: Weight-SVCCA by Probe Type",
        fontsize=10,
        pad=10,
    )

    sns.despine(left=True)
    save(fig, out_dir, output_name("svcca_by_probe_type", metric_col, multi_metric))


# ── Plot 3: Scatter — layer gap vs SVCCA ─────────────────────────────────────

def plot_layer_gap_scatter(df: pd.DataFrame, out_dir: Path, metric_col: str, multi_metric: bool):
    """Plot layer gap against the requested comparison metric."""
    df = df.dropna(subset=[metric_col])
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4.5))

    for pt in PROBE_ORDER:
        sub = df[df["probe_type"] == pt]
        if sub.empty:
            continue
        x_values = sub["layer_gap"].values
        y_values = sub[metric_col].values
        if len(sub) > 1 and np.std(x_values) > 0 and np.std(y_values) > 0:
            correlation = float(np.corrcoef(x_values, y_values)[0, 1])
        else:
            correlation = float("nan")
        correlation_text = f"r={correlation:.2f}" if np.isfinite(correlation) else "r=N/A"
        legend_label = f"{probe_label_with_rank(df, pt, metric_col)}, {correlation_text}"
        ax.scatter(
            sub["layer_gap"], sub[metric_col],
            label=legend_label,
            color=PROBE_COLORS[pt],
            s=60, alpha=0.75, edgecolors="white", linewidth=0.5,
            zorder=3,
        )


    ax.set_xlabel("Layer Gap  |gt_layer − out_layer|")
    ax.set_ylabel(metric_label(metric_col))
    ax.set_title(
        f"{dataset_scope_label(df)} | Layer Gap vs. {metric_label(metric_col)}",
        fontsize=11,
        pad=10,
    )
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="upper right")
    sns.despine(left=True)
    save(fig, out_dir, output_name("svcca_layer_gap_scatter", metric_col, multi_metric))


# ── Plot 4: Per-model bars (one figure per model) ────────────────────────────

def plot_per_model_bars(df: pd.DataFrame, out_dir: Path, metric_col: str, multi_metric: bool):
    """Save one bar chart per model with mean and sample SD by probe type."""
    df = df.dropna(subset=[metric_col])
    if df.empty:
        return
    models = [m for m in MODEL_ORDER if m in df["model"].unique()]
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
            vals = sub_m[sub_m["probe_type"] == pt][metric_col]
            means.append(vals.mean() if len(vals) > 0 else 0.0)
            stds.append(vals.std() if len(vals) > 1 else 0.0)
            labels.append(probe_label_with_rank(df, pt, metric_col, multiline=True))
            colors.append(PROBE_COLORS[pt])

        fig, ax = plt.subplots(figsize=(6.5, 4.5))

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
        ax.set_ylim(0, errorbar_upper_limit(means, stds))
        ax.set_ylabel(f"Mean {metric_label(metric_col)}")
        ax.set_xlabel("Probe Type")
        ax.set_title(
            f"{model_label} | {dataset_scope_label(df)}\n"
            f"{metric_label(metric_col)} (error bars: ±1 sample SD)",
            fontsize=11,
            pad=10,
        )
        sns.despine(left=True)

        save(
            fig,
            out_dir,
            output_name(f"svcca_per_model_{model_slug(model)}", metric_col, multi_metric),
        )


# ── Plot 5: Per-dataset grouped bars (one figure per dataset) ───────────────

def plot_per_dataset_bars(df: pd.DataFrame, out_dir: Path, metric_col: str, multi_metric: bool):
    """Save one grouped bar chart per dataset: models on x-axis, probe-type groups."""
    df = df.dropna(subset=[metric_col])
    if df.empty:
        return

    dataset_order = [d for d in SUPPORTED_DATASETS if d in df["dataset"].unique()]
    dataset_order.extend([d for d in sorted(df["dataset"].unique()) if d not in dataset_order])
    models = [m for m in MODEL_ORDER if m in df["model"].unique()]
    models.extend([m for m in sorted(df["model"].unique()) if m not in models])
    probes = [p for p in PROBE_ORDER if p in df["probe_type"].unique()]

    if not probes or not models:
        return

    x = np.arange(len(models))
    width = 0.8 / len(probes)
    offsets = (np.arange(len(probes)) - (len(probes) - 1) / 2.0) * width

    for dataset in dataset_order:
        sub_d = df[df["dataset"] == dataset]
        dataset_label = DATASET_SHORT.get(dataset, dataset)

        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        y_upper = 1.05

        for i, pt in enumerate(probes):
            means = []
            stds = []
            for model in models:
                vals = sub_d[(sub_d["model"] == model) & (sub_d["probe_type"] == pt)][metric_col]
                means.append(vals.mean() if len(vals) > 0 else 0.0)  # Use 0.0 instead of np.nan for matplotlib compatibility
                stds.append(vals.std() if len(vals) > 1 else 0.0)
            y_upper = max(y_upper, errorbar_upper_limit(means, stds))
            ax.bar(
                x + offsets[i],
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=probe_label_with_rank(df, pt, metric_col),
                color=PROBE_COLORS[pt],
                edgecolor="white",
                error_kw={"elinewidth": 1.0, "ecolor": "black"},
                zorder=3,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT.get(m, m) for m in models], fontsize=9)
        ax.set_ylim(0, y_upper)
        ax.set_ylabel(f"Mean {metric_label(metric_col)}")
        ax.set_xlabel("Model")
        ax.set_title(
            f"{dataset_label} | {metric_label(metric_col)}\n"
            "(error bars: ±1 sample SD)",
            fontsize=11,
            pad=10,
        )
        ax.legend(fontsize=8, loc="upper right", title="Probe", title_fontsize=8)
        sns.despine(left=True)

        save(
            fig,
            out_dir,
            output_name(f"svcca_per_dataset_{dataset_slug(dataset)}", metric_col, multi_metric),
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    global OUTPUT_FORMATS
    parser = argparse.ArgumentParser(description="Plot probe-comparison results from CSV")
    parser.add_argument(
        "--csv", type=str, default=str(_SCRIPT_DIR / "svcca_results.csv"),
        help="Path to svcca_results CSV (output of svcca_probe_comparison.py)"
    )
    parser.add_argument(
        "--out_dir", type=str, default=str(_SCRIPT_DIR / "plots_svcca"),
        help="Directory to save plots (created if absent)"
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        choices=list(METRIC_SPECS),
        default=None,
        help="Subset of comparison metrics to plot. Default: all available metrics in the CSV.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        choices=list(SUPPORTED_DATASETS),
        default=None,
        help="Optional dataset subset to plot. Default: use all datasets present in the CSV.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("pdf", "png"),
        default=("pdf", "png"),
        help="Figure formats to write. Default: pdf png.",
    )
    args = parser.parse_args()

    OUTPUT_FORMATS = tuple(args.formats)

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"[ERROR] CSV not found: {csv_path}")
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading: {csv_path}")
    df = load_csv(str(csv_path))
    if args.datasets is not None:
        selected_datasets = resolve_datasets(args.datasets, default=SUPPORTED_DATASETS)
        df = df[df["dataset"].isin(selected_datasets)].copy()
        if df.empty:
            print(f"[ERROR] No rows remain after filtering to datasets: {selected_datasets}")
            sys.exit(1)
    metrics = available_metrics(df)
    if args.metrics is not None:
        metrics = [m for m in args.metrics if m in metrics]
    if not metrics:
        print("[ERROR] No requested metric columns with data were found in the CSV.")
        sys.exit(1)
    probe_labels = [PROBE_LABELS.get(p, p) for p in sorted(df["probe_type"].unique())]
    dataset_labels = [DATASET_SHORT.get(d, d) for d in sorted(df["dataset"].unique())]
    print(f"  {len(df)} rows, probe types: {probe_labels}")
    print(f"  Models:   {sorted(df['model'].unique())}")
    print(f"  Datasets: {dataset_labels}")
    print(f"  Metrics:  {[metric_label(m) for m in metrics]}")
    print()
    print(f"  Formats:  {list(OUTPUT_FORMATS)}")

    print("Generating plots...")
    multi_metric = len(metrics) > 1
    for metric_col in metrics:
        plot_heatmap(df, out_dir, metric_col=metric_col, multi_metric=multi_metric)
        plot_probe_bar(df, out_dir, metric_col=metric_col, multi_metric=multi_metric)
        plot_layer_gap_scatter(df, out_dir, metric_col=metric_col, multi_metric=multi_metric)
        plot_per_model_bars(df, out_dir, metric_col=metric_col, multi_metric=multi_metric)
        plot_per_dataset_bars(df, out_dir, metric_col=metric_col, multi_metric=multi_metric)

    print(f"\nAll plots saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
