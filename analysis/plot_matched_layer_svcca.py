"""Generate PDF-only figures for an isolated matched-layer probe run."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from dataset_config import DATASET_LABELS, SUPPORTED_DATASETS, resolve_datasets


PROBE_ORDER = ("linear", "logistic", "mlp", "circular")
PROBE_LABELS = {"linear": "Lin", "logistic": "Log", "mlp": "MLP", "circular": "Circ"}
MODEL_ORDER = (
    "InternVL2-1B",
    "Qwen3-VL-2B-Instruct",
    "InternVL2-4B",
    "Qwen3-VL-8B-Instruct",
)
MODEL_LABELS = {
    "InternVL2-1B": "IV2-1B",
    "Qwen3-VL-2B-Instruct": "Q3-2B",
    "InternVL2-4B": "IV2-4B",
    "Qwen3-VL-8B-Instruct": "Q3-8B",
}
MODEL_COLORS = {
    "InternVL2-1B": "#4C72B0",
    "Qwen3-VL-2B-Instruct": "#DD8452",
    "InternVL2-4B": "#55A868",
    "Qwen3-VL-8B-Instruct": "#C44E52",
}
PROBE_COLORS = {
    "linear": "#4C72B0",
    "logistic": "#DD8452",
    "mlp": "#55A868",
    "circular": "#C44E52",
}

sns.set_theme(style="whitegrid", font_scale=1.0)


def save_pdf(fig, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.pdf"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def load_results(csv_path: Path, datasets: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    frame = frame[frame["dataset"].isin(datasets)].copy()
    if frame.empty:
        raise ValueError(f"No rows remain for datasets: {datasets}")
    if frame.duplicated(["seed", "model", "dataset", "probe_type", "layer"]).any():
        raise ValueError("Duplicate matched-layer result rows detected.")
    frame["layer_position"] = (
        frame.groupby("model")["layer"].rank(method="dense").astype(int)
    )
    positions_per_model = frame.groupby("model")["layer_position"].nunique()
    if positions_per_model.nunique() != 1:
        raise ValueError(f"Models do not share one layer-count design: {positions_per_model.to_dict()}")
    return frame


def scope_label(datasets: list[str]) -> str:
    if datasets == ["countbench"]:
        return "CountBench"
    if set(datasets) == set(SUPPORTED_DATASETS[:4]):
        return "Synthetic datasets"
    return ", ".join(DATASET_LABELS.get(dataset, dataset) for dataset in datasets)


def rank_label(frame: pd.DataFrame, probe_type: str) -> str:
    ranks = sorted(frame.loc[frame["probe_type"] == probe_type, "weight_svcca_k"].unique())
    base = PROBE_LABELS[probe_type]
    return f"{base} (k={int(ranks[0])})" if len(ranks) == 1 else base


def plot_similarity_curves(frame: pd.DataFrame, output_dir: Path, label: str) -> None:
    summary = (
        frame.groupby(["probe_type", "model", "layer_position"], as_index=False)
        .agg(relative_depth=("relative_depth", "mean"), similarity=("weight_svcca", "mean"))
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for axis, probe_type in zip(axes.flat, PROBE_ORDER):
        for model in MODEL_ORDER:
            subset = summary[
                (summary["probe_type"] == probe_type) & (summary["model"] == model)
            ].sort_values("relative_depth")
            if subset.empty:
                continue
            axis.plot(
                subset["relative_depth"],
                subset["similarity"],
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )
        axis.set_title(rank_label(frame, probe_type), fontsize=11, fontweight="bold")
        axis.set_xlim(0, 1.03)
        axis.set_ylim(0, 1.03)
        axis.set_xlabel("Relative layer depth")
        axis.set_ylabel("Mean weight-subspace similarity")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=False,
    )
    fig.suptitle(
        f"{label}: matched-layer gt_probe vs output_probe Weight-SVCCA",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_pdf(fig, output_dir, "matched_layer_weight_svcca_by_depth")


def plot_probe_summary(frame: pd.DataFrame, output_dir: Path, label: str) -> None:
    stats = (
        frame.groupby("probe_type")["weight_svcca"]
        .agg(["mean", "std", "count"])
        .reindex(PROBE_ORDER)
        .reset_index()
    )
    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    bars = axis.bar(
        [rank_label(frame, probe) for probe in stats["probe_type"]],
        stats["mean"],
        yerr=stats["std"],
        capsize=5,
        color=[PROBE_COLORS[probe] for probe in stats["probe_type"]],
        edgecolor="white",
        error_kw={"elinewidth": 1.3, "ecolor": "black"},
    )
    for bar, value in zip(bars, stats["mean"]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    upper = max(1.05, float((stats["mean"] + stats["std"]).max()) + 0.05)
    axis.set_ylim(0, upper)
    axis.set_ylabel("Mean weight-subspace similarity")
    axis.set_xlabel("Probe Type")
    axis.set_title("gt_probe vs output_probe: Weight-SVCCA by Probe Type")
    axis.text(
        0.99,
        0.98,
        f"{label}; error bars: ±1 sample SD",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#444444",
    )
    sns.despine(ax=axis, left=True)
    save_pdf(fig, output_dir, "matched_layer_weight_svcca_by_probe_type")


def plot_heatmaps(frame: pd.DataFrame, output_dir: Path, label: str) -> None:
    for probe_type in PROBE_ORDER:
        subset = frame[frame["probe_type"] == probe_type]
        pivot = subset.pivot_table(
            index="model",
            columns="layer_position",
            values="weight_svcca",
            aggfunc="mean",
        ).reindex(MODEL_ORDER)
        pivot.index = [MODEL_LABELS[model] for model in pivot.index]
        pivot.columns = [f"L{int(position)}/8" for position in pivot.columns]
        fig, axis = plt.subplots(figsize=(8, 3.6))
        sns.heatmap(
            pivot,
            ax=axis,
            vmin=0,
            vmax=1,
            cmap="viridis",
            annot=True,
            fmt=".2f",
            linewidths=0.4,
            linecolor="white",
        )
        axis.set_title(f"{label}: {rank_label(frame, probe_type)} matched-layer Weight-SVCCA")
        axis.set_xlabel("Prespecified layer position")
        axis.set_ylabel("Model")
        save_pdf(fig, output_dir, f"matched_layer_weight_svcca_heatmap_{probe_type}")


def plot_performance(frame: pd.DataFrame, output_dir: Path, label: str) -> None:
    melted = frame.melt(
        id_vars=["probe_type", "layer_position", "relative_depth"],
        value_vars=["gt_accuracy", "out_accuracy"],
        var_name="target",
        value_name="accuracy",
    )
    summary = (
        melted.groupby(["probe_type", "target", "layer_position"], as_index=False)
        .agg(relative_depth=("relative_depth", "mean"), accuracy=("accuracy", "mean"))
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    target_specs = {
        "gt_accuracy": ("gt_probe", "#4C72B0"),
        "out_accuracy": ("output_probe", "#DD8452"),
    }
    for axis, probe_type in zip(axes.flat, PROBE_ORDER):
        for target, (target_label, color) in target_specs.items():
            subset = summary[
                (summary["probe_type"] == probe_type) & (summary["target"] == target)
            ].sort_values("relative_depth")
            axis.plot(
                subset["relative_depth"],
                subset["accuracy"],
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=color,
                label=target_label,
            )
        axis.set_title(rank_label(frame, probe_type), fontsize=11, fontweight="bold")
        axis.set_xlim(0, 1.03)
        axis.set_ylim(0, 1.03)
        axis.set_xlabel("Relative layer depth")
        axis.set_ylabel("Mean held-out accuracy")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(f"{label}: matched-layer probe performance sanity check", fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_pdf(fig, output_dir, "matched_layer_probe_accuracy_by_depth")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, required=True)
    args = parser.parse_args()
    datasets = resolve_datasets(args.datasets, default=SUPPORTED_DATASETS)
    frame = load_results(args.csv, datasets)
    label = scope_label(datasets)
    plot_similarity_curves(frame, args.out_dir, label)
    plot_probe_summary(frame, args.out_dir, label)
    plot_heatmaps(frame, args.out_dir, label)
    plot_performance(frame, args.out_dir, label)
    print(f"Generated 7 PDF figures in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
