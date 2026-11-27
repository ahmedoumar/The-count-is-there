"""Replace the scoped matched-layer figures with publication-oriented PDFs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_matched_layer_svcca_paper as base


PROBE_ORDER = base.PROBE_ORDER
PROBE_LABELS = base.PROBE_LABELS
MODEL_ORDER = base.MODEL_ORDER
MODEL_COLORS = base.MODEL_COLORS
MODEL_MARKERS = base.MODEL_MARKERS
MODEL_LINESTYLES = base.MODEL_LINESTYLES
SCOPES = base.SCOPES
MODEL_SHORT_LABELS = {
    "InternVL2-1B": "IV2-1B",
    "InternVL2-4B": "IV2-4B",
    "Qwen3-VL-2B-Instruct": "Q3-VL-2B",
    "Qwen3-VL-8B-Instruct": "Q3-VL-8B",
}


def plot_scope_depth(
    frame: pd.DataFrame, scope: str, datasets: set[str], output_dir: Path
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 3.15), sharex=True, sharey=True)
    for panel, (axis, probe_type) in enumerate(zip(axes, PROBE_ORDER)):
        subset = frame[
            frame["dataset"].isin(datasets) & (frame["probe_type"] == probe_type)
        ]
        for model in MODEL_ORDER:
            seed_level = (
                subset[subset["model"] == model]
                .groupby(["seed", "layer_position"], as_index=False)
                .agg(
                    relative_depth=("relative_depth", "mean"),
                    similarity=("weight_svcca", "mean"),
                )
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
                markersize=3,
                linewidth=1.4,
            )
        axis.set_title(PROBE_LABELS[probe_type], fontweight="bold")
        axis.set_xlim(0, 1.03)
        axis.set_ylim(0, 1.02)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        axis.set_yticks(np.linspace(0, 1, 6))
        base.clean_axis(axis)
        base.panel_label(axis, "ABC"[panel])
    title = f"{scope}: same-layer gt_probe vs output_probe Weight-SVCCA"
    fig.suptitle(title, y=0.985)
    fig.legend(
        handles=base.model_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=4,
        frameon=False,
    )
    fig.supxlabel("Relative layer depth", y=0.02)
    fig.supylabel("Weight-subspace similarity", x=0.015)
    fig.subplots_adjust(
        left=0.075, right=0.995, top=0.75, bottom=0.16, wspace=0.14
    )
    return base.save_pdf(fig, output_dir, "matched_layer_weight_svcca_by_depth", title)


def plot_scope_summary(
    frame: pd.DataFrame, scope: str, datasets: set[str], output_dir: Path
) -> Path:
    fig, axis = plt.subplots(figsize=(7.3, 3.55))
    subset = frame[frame["dataset"].isin(datasets)]
    seed_level = (
        subset.groupby(["seed", "model", "probe_type"], as_index=False)["weight_svcca"]
        .mean()
    )
    offsets = dict(zip(MODEL_ORDER, np.linspace(-0.27, 0.27, len(MODEL_ORDER))))
    for probe_index, probe_type in enumerate(PROBE_ORDER):
        for model in MODEL_ORDER:
            values = seed_level.loc[
                (seed_level["probe_type"] == probe_type)
                & (seed_level["model"] == model),
                "weight_svcca",
            ].to_numpy()
            x = probe_index + offsets[model]
            axis.vlines(
                x, values.min(), values.max(), color=MODEL_COLORS[model], linewidth=0.85
            )
            axis.scatter(
                x + np.linspace(-0.018, 0.018, len(values)),
                values,
                s=12,
                facecolors="white",
                edgecolors=MODEL_COLORS[model],
                linewidths=0.6,
                zorder=3,
            )
            axis.scatter(
                x,
                values.mean(),
                s=29,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )
    axis.set_title(scope, fontweight="bold")
    axis.set_xticks(range(len(PROBE_ORDER)))
    axis.set_xticklabels([PROBE_LABELS[probe] for probe in PROBE_ORDER])
    axis.set_xlim(-0.55, len(PROBE_ORDER) - 0.45)
    axis.set_ylim(0, 1.02)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_ylabel("Weight-subspace similarity")
    base.clean_axis(axis)
    title = "gt_probe vs output_probe: Weight-SVCCA by Probe Type"
    fig.suptitle(title, y=0.985)
    fig.legend(
        handles=base.model_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        ncol=4,
        frameon=False,
    )
    fig.subplots_adjust(left=0.085, right=0.995, top=0.75, bottom=0.13)
    return base.save_pdf(
        fig, output_dir, "matched_layer_weight_svcca_by_probe_type", title
    )


def seed_range_limits(frame: pd.DataFrame) -> dict[str, float]:
    limits = {}
    for probe_type in PROBE_ORDER:
        maximum = 0.0
        for datasets in SCOPES.values():
            subset = frame[
                frame["dataset"].isin(datasets)
                & (frame["probe_type"] == probe_type)
            ]
            seed_level = (
                subset.groupby(["seed", "model", "layer_position"], as_index=False)[
                    "weight_svcca"
                ]
                .mean()
            )
            ranges = seed_level.groupby(["model", "layer_position"])[
                "weight_svcca"
            ].agg(lambda values: values.max() - values.min())
            maximum = max(maximum, float(ranges.max()))
        limits[probe_type] = max(0.05, float(np.ceil(maximum / 0.05) * 0.05))
    return limits


def draw_heatmap(
    fig: plt.Figure,
    axis: plt.Axes,
    matrix: np.ndarray,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
) -> None:
    image = axis.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    axis.set_title(title, fontweight="bold")
    axis.set_xticks(range(8))
    axis.set_xticklabels([f"L{position}/8" for position in range(1, 9)])
    axis.set_yticks(range(len(MODEL_ORDER)))
    axis.set_yticklabels([MODEL_SHORT_LABELS[model] for model in MODEL_ORDER])
    axis.set_xticks(np.arange(-0.5, 8, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(MODEL_ORDER), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.6)
    axis.tick_params(which="minor", bottom=False, left=False)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            normalized = (matrix[row, column] - vmin) / max(
                vmax - vmin, np.finfo(float).eps
            )
            color = "black" if normalized > 0.57 else "white"
            axis.text(
                column,
                row,
                f"{matrix[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=6.4,
                color=color,
            )
    colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.035)
    colorbar.ax.tick_params(labelsize=6.5, width=0.5)
    colorbar.outline.set_linewidth(0.5)


def plot_scope_heatmap(
    frame: pd.DataFrame,
    scope: str,
    datasets: set[str],
    probe_type: str,
    range_vmax: float,
    output_dir: Path,
) -> Path:
    subset = frame[
        frame["dataset"].isin(datasets) & (frame["probe_type"] == probe_type)
    ]
    seed_level = (
        subset.groupby(["seed", "model", "layer_position"], as_index=False)[
            "weight_svcca"
        ]
        .mean()
    )
    stats = (
        seed_level.groupby(["model", "layer_position"])["weight_svcca"]
        .agg(mean="mean", seed_range=lambda values: values.max() - values.min())
        .reset_index()
    )
    mean = (
        stats.pivot(index="model", columns="layer_position", values="mean")
        .reindex(index=MODEL_ORDER, columns=range(1, 9))
        .to_numpy()
    )
    spread = (
        stats.pivot(index="model", columns="layer_position", values="seed_range")
        .reindex(index=MODEL_ORDER, columns=range(1, 9))
        .to_numpy()
    )
    if not np.isfinite(mean).all() or not np.isfinite(spread).all():
        raise ValueError(f"Incomplete heatmap for {scope} {probe_type}.")
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.75), sharey=True)
    draw_heatmap(fig, axes[0], mean, "Mean", "viridis", 0, 1)
    draw_heatmap(fig, axes[1], spread, "Full seed range", "magma", 0, range_vmax)
    axes[1].tick_params(labelleft=False)
    base.panel_label(axes[0], "A", x=-0.16)
    base.panel_label(axes[1], "B", x=-0.16)
    title = f"{scope}: {PROBE_LABELS[probe_type]} same-layer Weight-SVCCA"
    fig.suptitle(title, y=0.985)
    fig.supxlabel("Prespecified layer position", y=0.02)
    fig.supylabel("Model", x=0.015)
    fig.subplots_adjust(
        left=0.075, right=0.98, top=0.80, bottom=0.13, wspace=0.29
    )
    return base.save_pdf(
        fig,
        output_dir,
        f"matched_layer_weight_svcca_heatmap_{probe_type}",
        title,
    )


def plot_scope_performance_depth(
    frame: pd.DataFrame, scope: str, datasets: set[str], output_dir: Path
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 4.65), sharex=True, sharey=True)
    for row, (target, column_name) in enumerate(
        (("gt_probe", "gt_accuracy"), ("output_probe", "out_accuracy"))
    ):
        for column, probe_type in enumerate(PROBE_ORDER):
            axis = axes[row, column]
            subset = frame[
                frame["dataset"].isin(datasets)
                & (frame["probe_type"] == probe_type)
            ]
            for model in MODEL_ORDER:
                seed_level = (
                    subset[subset["model"] == model]
                    .groupby(["seed", "layer_position"], as_index=False)
                    .agg(
                        relative_depth=("relative_depth", "mean"),
                        accuracy=(column_name, "mean"),
                    )
                )
                summary = (
                    seed_level.groupby("layer_position", as_index=False)
                    .agg(
                        relative_depth=("relative_depth", "mean"),
                        mean=("accuracy", "mean"),
                        low=("accuracy", "min"),
                        high=("accuracy", "max"),
                    )
                    .sort_values("layer_position")
                )
                color = MODEL_COLORS[model]
                axis.fill_between(
                    summary["relative_depth"],
                    summary["low"],
                    summary["high"],
                    color=color,
                    alpha=0.08,
                    linewidth=0,
                )
                axis.plot(
                    summary["relative_depth"],
                    summary["mean"],
                    color=color,
                    linestyle=MODEL_LINESTYLES[model],
                    marker=MODEL_MARKERS[model],
                    markersize=2.4,
                    linewidth=1.15,
                )
            if row == 0:
                axis.set_title(PROBE_LABELS[probe_type], fontweight="bold")
            axis.set_xlim(0, 1.03)
            axis.set_ylim(0, 1.02)
            axis.set_xticks([0, 0.5, 1.0])
            base.clean_axis(axis)
            base.panel_label(axis, "ABCDEF"[row * len(PROBE_ORDER) + column], x=0.01)
    title = f"{scope}: probe performance across prescribed layers"
    fig.suptitle(title, y=0.985)
    fig.legend(
        handles=base.model_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
        frameon=False,
    )
    fig.supxlabel("Relative layer depth", y=0.02)
    fig.supylabel("Held-out accuracy", x=0.015)
    for row, target in enumerate(("gt_probe", "output_probe")):
        axes[row, -1].text(
            1.08,
            0.5,
            target,
            transform=axes[row, -1].transAxes,
            rotation=-90,
            ha="center",
            va="center",
            fontweight="bold",
        )
    fig.subplots_adjust(
        left=0.075, right=0.94, top=0.82, bottom=0.11, wspace=0.17, hspace=0.20
    )
    return base.save_pdf(
        fig, output_dir, "matched_layer_probe_accuracy_by_depth", title
    )


def regenerate_scope(
    frame: pd.DataFrame,
    scope: str,
    datasets: set[str],
    output_dir: Path,
    range_limits: dict[str, float],
) -> list[Path]:
    paths = [
        plot_scope_depth(frame, scope, datasets, output_dir),
        plot_scope_summary(frame, scope, datasets, output_dir),
    ]
    for probe_type in PROBE_ORDER:
        paths.append(
            plot_scope_heatmap(
                frame,
                scope,
                datasets,
                probe_type,
                range_limits[probe_type],
                output_dir,
            )
        )
    paths.append(plot_scope_performance_depth(frame, scope, datasets, output_dir))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    base.configure_style()
    frame = base.load_results(args.csv)
    range_limits = seed_range_limits(frame)
    paths = []
    for scope, datasets in SCOPES.items():
        paths.extend(
            regenerate_scope(
                frame,
                scope,
                datasets,
                args.out_root / scope.lower(),
                range_limits,
            )
        )
    print(f"Regenerated {len(paths)} publication PDFs below {args.out_root.resolve()}")


if __name__ == "__main__":
    main()
