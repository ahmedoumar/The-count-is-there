"""Generate publication-oriented PDF figures for the matched-layer SVCCA run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from train_matched_layer_probes import clamp_count, parse_response


PROBE_ORDER = ("logistic", "mlp", "circular")
PRIMARY_PROBES = PROBE_ORDER
DATASET_PROBES = ("circular", "logistic", "mlp")
PROBE_LABELS = {
    "linear": "Linear (k=1)",
    "logistic": "Logistic (k=8)",
    "mlp": "MLP (k=8)",
    "circular": "Circular (k=2)",
}
MODEL_ORDER = (
    "InternVL2-1B",
    "InternVL2-4B",
    "Qwen3-VL-2B-Instruct",
    "Qwen3-VL-8B-Instruct",
)
MODEL_LABELS = {
    "InternVL2-1B": "InternVL2-1B",
    "InternVL2-4B": "InternVL2-4B",
    "Qwen3-VL-2B-Instruct": "Qwen3-VL-2B",
    "Qwen3-VL-8B-Instruct": "Qwen3-VL-8B",
}
MODEL_COLORS = {
    "InternVL2-1B": "#0072B2",
    "InternVL2-4B": "#56B4E9",
    "Qwen3-VL-2B-Instruct": "#D55E00",
    "Qwen3-VL-8B-Instruct": "#009E73",
}
MODEL_MARKERS = {
    "InternVL2-1B": "o",
    "InternVL2-4B": "s",
    "Qwen3-VL-2B-Instruct": "^",
    "Qwen3-VL-8B-Instruct": "D",
}
MODEL_LINESTYLES = {
    "InternVL2-1B": "-",
    "InternVL2-4B": "--",
    "Qwen3-VL-2B-Instruct": "-.",
    "Qwen3-VL-8B-Instruct": ":",
}
SYNTHETIC_DATASETS = {
    "diff_col_diff_shape",
    "diff_col_sing_shape",
    "sing_col_diff_shape",
    "sing_col_sing_shape",
}
SCOPES = {
    "Synthetic": SYNTHETIC_DATASETS,
    "CountBench": {"countbench"},
}
DATASET_ORDER = (
    "countbench",
    "diff_col_diff_shape",
    "diff_col_sing_shape",
    "sing_col_diff_shape",
    "sing_col_sing_shape",
)
DATASET_LABELS = {
    "countbench": "CountBench",
    "diff_col_diff_shape": "Different color,\ndifferent shape",
    "diff_col_sing_shape": "Different color,\nsingle shape",
    "sing_col_diff_shape": "Single color,\ndifferent shape",
    "sing_col_sing_shape": "Single color,\nsingle shape",
}
EXPECTED_K = {"linear": 1, "circular": 2, "logistic": 8, "mlp": 8}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 7,
            "figure.titlesize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def clean_axis(axis: plt.Axes, grid: bool = True) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if grid:
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.75)
        axis.set_axisbelow(True)


def panel_label(axis: plt.Axes, label: str, x: float = -0.16) -> None:
    axis.text(
        x,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="top",
    )


def save_pdf(fig: plt.Figure, output_dir: Path, name: str, title: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.pdf"
    fig.savefig(
        path,
        format="pdf",
        bbox_inches="tight",
        metadata={"Title": title, "Subject": "Matched-layer Weight-SVCCA analysis"},
    )
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def load_results(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    required = {
        "seed",
        "split_seed",
        "init_seed",
        "model",
        "dataset",
        "probe_type",
        "layer",
        "relative_depth",
        "requested_k",
        "weight_svcca_k",
        "weight_svcca",
        "gt_accuracy",
        "out_accuracy",
        "gt_majority_baseline",
        "out_majority_baseline",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Result table is missing columns: {sorted(missing)}")
    if set(frame["split_seed"].astype(int)) != {42}:
        raise ValueError("Matched-layer figures require the fixed seed-42 split.")
    if not (frame["seed"].astype(int) == frame["init_seed"].astype(int)).all():
        raise ValueError("The seed alias must equal init_seed.")
    key = ["seed", "model", "dataset", "probe_type", "layer"]
    if frame.duplicated(key).any():
        raise ValueError("Duplicate matched-layer rows detected.")
    if not frame["weight_svcca"].between(0, 1).all():
        raise ValueError("Weight-SVCCA values must lie in [0, 1].")
    for probe_type, expected in EXPECTED_K.items():
        subset = frame[frame["probe_type"] == probe_type]
        if set(subset["requested_k"].astype(int)) != {expected}:
            raise ValueError(f"Unexpected requested rank for {probe_type}.")
        if set(subset["weight_svcca_k"].astype(int)) != {expected}:
            raise ValueError(f"Unexpected effective rank for {probe_type}.")
    layer_maps = {
        model: {layer: position + 1 for position, layer in enumerate(sorted(layers))}
        for model, layers in frame.groupby("model")["layer"].unique().items()
    }
    if any(len(mapping) != 8 for mapping in layer_maps.values()):
        raise ValueError("Every model must have exactly eight prescribed layers.")
    frame = frame.copy()
    frame["layer_position"] = [
        layer_maps[model][layer] for model, layer in zip(frame["model"], frame["layer"])
    ]
    return frame


def model_legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model],
            linestyle=MODEL_LINESTYLES[model],
            marker=MODEL_MARKERS[model],
            markersize=4,
            linewidth=1.5,
            label=MODEL_LABELS[model],
        )
        for model in MODEL_ORDER
    ]


def plot_depth(frame: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 5.15), sharex=True, sharey=True)
    panel_names = iter("ABCDEF")
    for row, (scope, datasets) in enumerate(SCOPES.items()):
        for column, probe_type in enumerate(PRIMARY_PROBES):
            axis = axes[row, column]
            subset = frame[
                frame["dataset"].isin(datasets) & (frame["probe_type"] == probe_type)
            ]
            for model in MODEL_ORDER:
                model_rows = subset[subset["model"] == model]
                seed_level = (
                    model_rows.groupby(["seed", "layer_position"], as_index=False)
                    .agg(
                        relative_depth=("relative_depth", "mean"),
                        similarity=("weight_svcca", "mean"),
                    )
                    .sort_values(["seed", "layer_position"])
                )
                summary = (
                    seed_level.groupby("layer_position", as_index=False)
                    .agg(
                        relative_depth=("relative_depth", "mean"),
                        mean=("similarity", "mean"),
                        low=("similarity", "min"),
                        high=("similarity", "max"),
                    )
                    .sort_values("layer_position")
                )
                color = MODEL_COLORS[model]
                axis.fill_between(
                    summary["relative_depth"],
                    summary["low"],
                    summary["high"],
                    color=color,
                    alpha=0.10,
                    linewidth=0,
                )
                axis.plot(
                    summary["relative_depth"],
                    summary["mean"],
                    color=color,
                    linestyle=MODEL_LINESTYLES[model],
                    marker=MODEL_MARKERS[model],
                    markersize=2.8,
                    linewidth=1.35,
                )
            if row == 0:
                axis.set_title(PROBE_LABELS[probe_type], fontweight="bold")
            axis.set_xlim(0, 1.03)
            axis.set_ylim(0, 1.02)
            axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            axis.set_yticks(np.linspace(0, 1, 6))
            clean_axis(axis)
            panel_label(axis, next(panel_names))
    fig.suptitle("Same-layer gt_probe vs output_probe Weight-SVCCA", y=0.985)
    fig.legend(
        handles=model_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=4,
        frameon=False,
    )
    fig.supxlabel("Relative layer depth", y=0.02)
    fig.supylabel("Weight-subspace similarity", x=0.015)
    for row, scope in enumerate(SCOPES):
        axes[row, -1].text(
            1.08,
            0.5,
            scope,
            transform=axes[row, -1].transAxes,
            rotation=-90,
            ha="center",
            va="center",
            fontweight="bold",
        )
    fig.subplots_adjust(
        left=0.085, right=0.95, top=0.855, bottom=0.10, wspace=0.20, hspace=0.25
    )
    return save_pdf(fig, output_dir, "paper_weight_svcca_depth", fig._suptitle.get_text())


def plot_depth_by_dataset(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    paths = []
    for dataset in DATASET_ORDER:
        dataset_rows = frame[frame["dataset"].eq(dataset)]
        fig, axes = plt.subplots(1, 3, figsize=(7.3, 3.15), sharex=True, sharey=True)
        for panel, (axis, probe_type) in enumerate(zip(axes, PRIMARY_PROBES)):
            subset = dataset_rows[dataset_rows["probe_type"].eq(probe_type)]
            for model in MODEL_ORDER:
                model_rows = subset[subset["model"].eq(model)]
                seed_level = (
                    model_rows.groupby(["init_seed", "layer_position"], as_index=False)
                    .agg(
                        relative_depth=("relative_depth", "mean"),
                        similarity=("weight_svcca", "mean"),
                    )
                    .sort_values(["init_seed", "layer_position"])
                )
                seed_counts = seed_level.groupby("layer_position").size()
                if set(seed_counts) != {3}:
                    raise ValueError(
                        f"Expected three seeds per layer for {dataset}, "
                        f"{probe_type}, {model}."
                    )
                summary = (
                    seed_level.groupby("layer_position", as_index=False)
                    .agg(
                        relative_depth=("relative_depth", "mean"),
                        mean=("similarity", "mean"),
                        low=("similarity", "min"),
                        high=("similarity", "max"),
                    )
                    .sort_values("layer_position")
                )
                color = MODEL_COLORS[model]
                axis.fill_between(
                    summary["relative_depth"],
                    summary["low"],
                    summary["high"],
                    color=color,
                    alpha=0.10,
                    linewidth=0,
                )
                axis.plot(
                    summary["relative_depth"],
                    summary["mean"],
                    color=color,
                    linestyle=MODEL_LINESTYLES[model],
                    marker=MODEL_MARKERS[model],
                    markersize=2.8,
                    linewidth=1.35,
                )
            axis.set_title(PROBE_LABELS[probe_type], fontweight="bold")
            axis.set_xlim(0, 1.03)
            axis.set_ylim(0, 1.02)
            axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            axis.set_yticks(np.linspace(0, 1, 6))
            clean_axis(axis)
            panel_label(axis, "ABC"[panel])

        dataset_label = DATASET_LABELS[dataset].replace("\n", " ")
        title = dataset_label
        fig.suptitle(title, y=0.985)
        fig.legend(
            handles=model_legend_handles(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.89),
            ncol=4,
            frameon=False,
        )
        fig.supxlabel("Relative layer depth", y=0.02)
        fig.supylabel("Weight-subspace similarity", x=0.015)
        fig.subplots_adjust(
            left=0.075, right=0.995, top=0.75, bottom=0.16, wspace=0.14
        )
        paths.append(
            save_pdf(
                fig,
                output_dir / "by_dataset" / dataset,
                "paper_weight_svcca_depth",
                title,
            )
        )
    return paths


def plot_summary(frame: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.45), sharey=True)
    model_offsets = dict(zip(MODEL_ORDER, np.linspace(-0.27, 0.27, len(MODEL_ORDER))))
    for panel, (axis, (scope, datasets)) in enumerate(zip(axes, SCOPES.items())):
        subset = frame[frame["dataset"].isin(datasets)]
        seed_level = (
            subset.groupby(["seed", "model", "probe_type"], as_index=False)["weight_svcca"]
            .mean()
        )
        for probe_index, probe_type in enumerate(PROBE_ORDER):
            for model in MODEL_ORDER:
                values = seed_level.loc[
                    (seed_level["probe_type"] == probe_type) & (seed_level["model"] == model),
                    "weight_svcca",
                ].to_numpy()
                x = probe_index + model_offsets[model]
                axis.vlines(x, values.min(), values.max(), color=MODEL_COLORS[model], linewidth=0.8)
                seed_offsets = np.linspace(-0.018, 0.018, len(values))
                axis.scatter(
                    x + seed_offsets,
                    values,
                    s=10,
                    facecolors="white",
                    edgecolors=MODEL_COLORS[model],
                    linewidths=0.55,
                    zorder=3,
                )
                axis.scatter(
                    x,
                    values.mean(),
                    s=24,
                    color=MODEL_COLORS[model],
                    marker=MODEL_MARKERS[model],
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=4,
                )
        axis.set_title(scope, fontweight="bold")
        axis.set_xticks(range(len(PROBE_ORDER)))
        axis.set_xticklabels([PROBE_LABELS[probe] for probe in PROBE_ORDER], rotation=18, ha="right")
        axis.set_xlim(-0.55, len(PROBE_ORDER) - 0.45)
        axis.set_ylim(0, 1.02)
        axis.set_yticks(np.linspace(0, 1, 6))
        clean_axis(axis)
        panel_label(axis, "AB"[panel])
    title = "gt_probe vs output_probe: Weight-SVCCA by Probe Type"
    fig.suptitle(title, y=0.985)
    fig.legend(
        handles=model_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=4,
        frameon=False,
    )
    fig.supylabel("Weight-subspace similarity", x=0.015)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.79, bottom=0.18, wspace=0.12)
    return save_pdf(fig, output_dir, "paper_weight_svcca_summary", title)


def plot_dataset_by_probe(frame: pd.DataFrame, output_dir: Path) -> Path:
    """Plot hierarchical dataset-probe means in one heatmap per model."""
    subset = frame[frame["probe_type"].isin(DATASET_PROBES)]
    layer_counts = subset.groupby(
        ["init_seed", "model", "dataset", "probe_type"]
    ).size()
    if set(layer_counts) != {8}:
        raise ValueError("Every initialization estimate must contain eight layers.")

    seed_level = (
        subset.groupby(
            ["init_seed", "model", "dataset", "probe_type"], as_index=False
        )["weight_svcca"]
        .mean()
        .rename(columns={"weight_svcca": "seed_mean"})
    )
    seed_counts = seed_level.groupby(["model", "dataset", "probe_type"]).size()
    if set(seed_counts) != {3}:
        raise ValueError("Every heatmap cell must contain three initialization seeds.")
    cell_means = (
        seed_level.groupby(["model", "dataset", "probe_type"], as_index=False)[
            "seed_mean"
        ]
        .mean()
        .rename(columns={"seed_mean": "similarity"})
    )

    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.4), sharex=True, sharey=True)
    image = None
    for panel, (axis, model) in enumerate(zip(axes.flat, MODEL_ORDER)):
        matrix = (
            cell_means[cell_means["model"] == model]
            .pivot(index="dataset", columns="probe_type", values="similarity")
            .reindex(index=DATASET_ORDER, columns=DATASET_PROBES)
            .to_numpy()
        )
        if matrix.shape != (len(DATASET_ORDER), len(DATASET_PROBES)):
            raise ValueError(f"Incomplete dataset-probe matrix for {model}.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite dataset-probe estimate for {model}.")

        image = axis.imshow(
            matrix,
            cmap="cividis",
            vmin=0,
            vmax=1,
            aspect="auto",
            interpolation="none",
        )
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = float(matrix[row, column])
                red, green, blue, _ = image.cmap(image.norm(value))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                axis.text(
                    column,
                    row,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="#111111" if luminance > 0.48 else "white",
                    fontsize=8,
                    fontweight="bold",
                )

        axis.set_title(
            f"{'ABCD'[panel]}   {MODEL_LABELS[model]}",
            loc="left",
            fontweight="bold",
            pad=7,
        )
        axis.set_xticks(range(len(DATASET_PROBES)))
        axis.set_xticklabels([PROBE_LABELS[probe] for probe in DATASET_PROBES])
        axis.set_yticks(range(len(DATASET_ORDER)))
        axis.set_yticklabels([DATASET_LABELS[dataset] for dataset in DATASET_ORDER])
        axis.tick_params(
            axis="x", labelbottom=panel >= 2, bottom=False, top=False, length=0
        )
        axis.tick_params(
            axis="y", labelleft=panel % 2 == 0, left=False, right=False, length=0
        )
        axis.set_xticks(np.arange(-0.5, len(DATASET_PROBES), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(DATASET_ORDER), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.1)
        axis.tick_params(which="minor", bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_visible(False)

    title = "gt_probe vs output_probe: Weight-SVCCA by Dataset and Probe"
    fig.suptitle(title, y=0.985)
    fig.supxlabel("Probe type", y=0.025)
    fig.supylabel("Dataset", x=0.015)
    fig.subplots_adjust(
        left=0.215, right=0.88, top=0.90, bottom=0.12, wspace=0.10, hspace=0.22
    )
    color_axis = fig.add_axes([0.905, 0.18, 0.018, 0.64])
    colorbar = fig.colorbar(image, cax=color_axis, ticks=[0, 0.25, 0.5, 0.75, 1.0])
    colorbar.set_label("Mean matched-layer Weight-SVCCA")
    return save_pdf(fig, output_dir, "paper_weight_svcca_by_dataset_probe", title)


def load_target_agreement(frame: pd.DataFrame, input_root: Path) -> pd.DataFrame:
    records = []
    units = frame[["seed", "split_seed", "model", "dataset"]].drop_duplicates()
    for row in units.itertuples(index=False):
        path = (
            input_root
            / f"probing_results_SEED_{int(row.split_seed)}"
            / f"training_samples_{row.dataset}_{row.model}.json"
        )
        samples = json.loads(path.read_text())
        agreements = [
            int(sample["count"])
            == clamp_count(parse_response(sample.get("model_response", "")))
            for sample in samples
        ]
        records.append(
            {
                "seed": int(row.seed),
                "model": row.model,
                "dataset": row.dataset,
                "target_agreement": float(np.mean(agreements)),
            }
        )
    return pd.DataFrame(records)


def plot_agreement_control(
    frame: pd.DataFrame, agreement: pd.DataFrame, output_dir: Path
) -> Path:
    unit_similarity = (
        frame[frame["probe_type"].isin(PRIMARY_PROBES)]
        .groupby(["seed", "model", "dataset", "probe_type"], as_index=False)["weight_svcca"]
        .mean()
        .merge(agreement, on=["seed", "model", "dataset"], validate="many_to_one")
    )
    unit_similarity["scope"] = np.where(
        unit_similarity["dataset"].eq("countbench"), "CountBench", "Synthetic"
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.95), sharex=True, sharey=True)
    for panel, (axis, probe_type) in enumerate(zip(axes, PRIMARY_PROBES)):
        subset = unit_similarity[unit_similarity["probe_type"] == probe_type]
        for scope, marker in (("Synthetic", "o"), ("CountBench", "^")):
            scope_rows = subset[subset["scope"] == scope]
            for model in MODEL_ORDER:
                points = scope_rows[scope_rows["model"] == model]
                axis.scatter(
                    points["target_agreement"],
                    points["weight_svcca"],
                    s=17 if scope == "Synthetic" else 24,
                    marker=marker,
                    color=MODEL_COLORS[model],
                    alpha=0.72,
                    edgecolors="white",
                    linewidths=0.35,
                )
        x = subset["target_agreement"].to_numpy()
        y = subset["weight_svcca"].to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        grid = np.linspace(x.min(), x.max(), 100)
        axis.plot(grid, slope * grid + intercept, color="#333333", linestyle="--", linewidth=1)
        correlation = float(np.corrcoef(x, y)[0, 1])
        axis.text(
            0.05,
            0.93,
            f"r = {correlation:.2f}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            fontweight="bold",
        )
        axis.set_title(PROBE_LABELS[probe_type], fontweight="bold")
        axis.set_xlim(0.15, 0.95)
        axis.set_ylim(0.15, 0.95)
        axis.set_xticks([0.2, 0.4, 0.6, 0.8])
        axis.set_yticks([0.2, 0.4, 0.6, 0.8])
        clean_axis(axis)
        panel_label(axis, "ABC"[panel])
    scope_handles = [
        Line2D([0], [0], marker="o", color="#555555", linestyle="", markersize=4, label="Synthetic"),
        Line2D([0], [0], marker="^", color="#555555", linestyle="", markersize=4.5, label="CountBench"),
    ]
    title = "Weight-SVCCA tracks GT-output target agreement"
    fig.suptitle(title, y=0.985)
    fig.legend(
        handles=model_legend_handles() + scope_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=6,
        frameon=False,
    )
    fig.supxlabel("GT-output agreement in training labels", y=0.02)
    fig.supylabel("Mean Weight-SVCCA", x=0.015)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.76, bottom=0.16, wspace=0.14)
    return save_pdf(fig, output_dir, "paper_target_agreement_control", title)


def plot_performance_control(frame: pd.DataFrame, output_dir: Path) -> Path:
    unit = frame.groupby(
        ["seed", "model", "dataset", "probe_type"], as_index=False
    )[["gt_accuracy", "out_accuracy"]].mean()
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.0), sharex=True, sharey=True)
    panel_names = iter("ABCD")
    model_offsets = dict(zip(MODEL_ORDER, np.linspace(-0.27, 0.27, len(MODEL_ORDER))))
    for row, (scope, datasets) in enumerate(SCOPES.items()):
        for column, (target, accuracy_column) in enumerate(
            (("gt_probe", "gt_accuracy"), ("output_probe", "out_accuracy"))
        ):
            axis = axes[row, column]
            subset = unit[unit["dataset"].isin(datasets)]
            for probe_index, probe_type in enumerate(PROBE_ORDER):
                for model in MODEL_ORDER:
                    values = subset.loc[
                        (subset["probe_type"] == probe_type) & (subset["model"] == model),
                        accuracy_column,
                    ].to_numpy()
                    center = probe_index + model_offsets[model]
                    jitter = np.linspace(-0.025, 0.025, len(values))
                    axis.scatter(
                        center + jitter,
                        values,
                        s=10,
                        color=MODEL_COLORS[model],
                        alpha=0.32,
                        linewidths=0,
                    )
                    axis.scatter(
                        center,
                        values.mean(),
                        s=25,
                        color=MODEL_COLORS[model],
                        marker=MODEL_MARKERS[model],
                        edgecolors="white",
                        linewidths=0.45,
                        zorder=4,
                    )
            if row == 0:
                axis.set_title(target, fontweight="bold")
            if row == 1:
                axis.set_xticks(range(len(PROBE_ORDER)))
                axis.set_xticklabels(
                    [PROBE_LABELS[probe] for probe in PROBE_ORDER], rotation=18, ha="right"
                )
            axis.set_xlim(-0.55, len(PROBE_ORDER) - 0.45)
            axis.set_ylim(0, 1.02)
            clean_axis(axis)
            panel_label(axis, next(panel_names), x=0.01)
    title = "Held-out probe accuracy"
    fig.suptitle(title, y=0.985)
    fig.legend(
        handles=model_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=4,
        frameon=False,
    )
    fig.supylabel("Held-out accuracy", x=0.015)
    for row, scope in enumerate(SCOPES):
        axes[row, -1].text(
            1.08,
            0.5,
            scope,
            transform=axes[row, -1].transAxes,
            rotation=-90,
            ha="center",
            va="center",
            fontweight="bold",
        )
    fig.subplots_adjust(
        left=0.075, right=0.95, top=0.85, bottom=0.13, wspace=0.13, hspace=0.19
    )
    return save_pdf(fig, output_dir, "paper_probe_performance_control", title)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=Path("scripts"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    configure_style()
    frame = load_results(args.csv)
    agreement = load_target_agreement(frame, args.input_root)
    paths = [
        plot_depth(frame, args.out_dir),
        *plot_depth_by_dataset(frame, args.out_dir),
        plot_summary(frame, args.out_dir),
        plot_dataset_by_probe(frame, args.out_dir),
        plot_agreement_control(frame, agreement, args.out_dir),
        plot_performance_control(frame, args.out_dir),
    ]
    print(f"Generated {len(paths)} publication PDFs in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
