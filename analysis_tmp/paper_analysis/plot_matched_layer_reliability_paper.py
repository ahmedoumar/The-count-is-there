"""Generate publication PDFs for fixed-split initialization reliability."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import plot_matched_layer_cka_paper as base


PROBE_ORDER = base.PRIMARY_PROBES
PROBE_LABELS = base.PROBE_LABELS
MODEL_ORDER = base.MODEL_ORDER
MODEL_LABELS = base.MODEL_LABELS
MODEL_COLORS = base.MODEL_COLORS
MODEL_MARKERS = base.MODEL_MARKERS
MODEL_LINESTYLES = base.MODEL_LINESTYLES
SCOPES = base.SCOPES
DATASET_ORDER = base.DATASET_ORDER
DATASET_LABELS = base.DATASET_LABELS
METRICS = {
    "weight_svcca": "Weight-SVCCA",
    "weight_cka": "Weight-CKA",
}
COMPARISONS = {
    "gt_gt_different_initialization": "GT-GT",
    "output_output_different_initialization": "Out-Out",
}
EXPECTED_PAIRS = {(6, 24), (6, 42), (24, 42)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_figures_in_manifest(output_dir: Path, paths: list[Path]) -> None:
    manifest_path = output_dir.resolve().parents[1] / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot record figures without run manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    manifest["figure_format"] = "PDF only"
    manifest["figure_count"] = len(paths)
    manifest["dataset_specific_figure_count"] = 10
    manifest["included_probe_types_in_figures"] = list(PROBE_ORDER)
    manifest["linear_probe_in_figures"] = False
    manifest["figures"] = [
        {"path": str(path.resolve()), "sha256": _sha256(path)} for path in paths
    ]
    temporary = manifest_path.with_suffix(".json.tmp")
    with temporary.open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, manifest_path)


def save_pdf(fig: plt.Figure, output_dir: Path, name: str, title: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.pdf"
    fig.savefig(
        path,
        format="pdf",
        bbox_inches="tight",
        metadata={
            "Title": title,
            "Subject": "Fixed-split initialization-only probe reliability",
        },
    )
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def load_pairwise(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "model",
        "dataset",
        "probe_type",
        "layer",
        "relative_depth",
        "comparison_type",
        "target",
        "initialization_seed_a",
        "initialization_seed_b",
        "split_seed",
        "same_split",
        "only_initialization_differs",
        *METRICS,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Pairwise table is missing columns: {sorted(missing)}")
    key = [
        "model",
        "dataset",
        "probe_type",
        "layer",
        "comparison_type",
        "initialization_seed_a",
        "initialization_seed_b",
    ]
    if frame.duplicated(key).any():
        raise ValueError("Duplicate initialization comparisons detected.")
    if len(frame) != 3840:
        raise ValueError(f"Expected 3,840 pairwise rows, found {len(frame)}.")
    if set(frame["comparison_type"]) != set(COMPARISONS):
        raise ValueError("Unexpected comparison types in pairwise table.")
    if set(frame["split_seed"]) != {42}:
        raise ValueError("Figures require exactly the fixed seed-42 split.")
    for column in ("same_split", "only_initialization_differs"):
        if not frame[column].astype(bool).all():
            raise ValueError(f"Every row must satisfy {column}=True.")
    if not all(frame[column].between(0, 1).all() for column in METRICS):
        raise ValueError("A similarity value lies outside [0, 1].")
    observed_pairs = set(
        zip(frame["initialization_seed_a"], frame["initialization_seed_b"])
    )
    if observed_pairs != EXPECTED_PAIRS:
        raise ValueError(f"Unexpected initialization pairs: {sorted(observed_pairs)}")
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
    frame["init_pair"] = list(
        zip(frame["initialization_seed_a"], frame["initialization_seed_b"])
    )
    return frame


def _row_specs() -> list[tuple[str, set[str], str]]:
    return [
        (scope, datasets, comparison)
        for scope, datasets in SCOPES.items()
        for comparison in COMPARISONS
    ]


def plot_depth(frame: pd.DataFrame, metric: str, output_dir: Path) -> Path:
    metric_label = METRICS[metric]
    rows = _row_specs()
    fig, axes = plt.subplots(
        len(rows),
        len(PROBE_ORDER),
        figsize=(7.3, 7.15),
        sharex=True,
        sharey=True,
    )
    panel_names = iter("ABCDEFGHIJKLMNOP")
    for row_index, (scope, datasets, comparison) in enumerate(rows):
        for column_index, probe_type in enumerate(PROBE_ORDER):
            axis = axes[row_index, column_index]
            subset = frame[
                frame["dataset"].isin(datasets)
                & frame["comparison_type"].eq(comparison)
                & frame["probe_type"].eq(probe_type)
            ]
            for model in MODEL_ORDER:
                model_rows = subset[subset["model"].eq(model)]
                pair_level = (
                    model_rows.groupby(
                        ["init_pair", "layer_position"], as_index=False
                    )
                    .agg(
                        relative_depth=("relative_depth", "mean"),
                        similarity=(metric, "mean"),
                    )
                    .sort_values(["init_pair", "layer_position"])
                )
                color = MODEL_COLORS[model]
                for _, pair_rows in pair_level.groupby("init_pair", sort=True):
                    axis.plot(
                        pair_rows["relative_depth"],
                        pair_rows["similarity"],
                        color=color,
                        linewidth=0.55,
                        alpha=0.22,
                    )
                summary = (
                    pair_level.groupby("layer_position", as_index=False)
                    .agg(
                        relative_depth=("relative_depth", "mean"),
                        similarity=("similarity", "mean"),
                    )
                    .sort_values("layer_position")
                )
                axis.plot(
                    summary["relative_depth"],
                    summary["similarity"],
                    color=color,
                    linestyle=MODEL_LINESTYLES[model],
                    marker=MODEL_MARKERS[model],
                    markersize=2.3,
                    linewidth=1.25,
                )
            if row_index == 0:
                axis.set_title(PROBE_LABELS[probe_type], fontweight="bold")
            axis.set_xlim(0, 1.03)
            axis.set_ylim(0, 1.02)
            axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            axis.set_yticks(np.linspace(0, 1, 6))
            base.clean_axis(axis)
            base.panel_label(axis, next(panel_names), x=-0.24)
        axes[row_index, -1].text(
            1.08,
            0.5,
            f"{scope}  {COMPARISONS[comparison]}",
            transform=axes[row_index, -1].transAxes,
            rotation=-90,
            ha="center",
            va="center",
            fontweight="bold",
        )
    title = f"Initialization-only probe reliability: {metric_label}"
    fig.suptitle(title, y=0.993)
    fig.legend(
        handles=base.model_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=4,
        frameon=False,
    )
    fig.supxlabel("Relative layer depth", y=0.012)
    fig.supylabel(metric_label, x=0.012)
    fig.subplots_adjust(
        left=0.085,
        right=0.95,
        top=0.90,
        bottom=0.065,
        wspace=0.18,
        hspace=0.24,
    )
    return save_pdf(
        fig,
        output_dir,
        f"paper_{metric}_initialization_reliability_by_depth",
        title,
    )


def plot_depth_by_dataset(
    frame: pd.DataFrame, metric: str, output_dir: Path
) -> list[Path]:
    metric_label = METRICS[metric]
    paths = []
    for dataset in DATASET_ORDER:
        dataset_rows = frame[frame["dataset"].eq(dataset)]
        fig, axes = plt.subplots(2, 3, figsize=(7.3, 4.55), sharex=True, sharey=True)
        for row_index, comparison in enumerate(COMPARISONS):
            for column_index, probe_type in enumerate(PROBE_ORDER):
                axis = axes[row_index, column_index]
                subset = dataset_rows[
                    dataset_rows["comparison_type"].eq(comparison)
                    & dataset_rows["probe_type"].eq(probe_type)
                ]
                for model in MODEL_ORDER:
                    model_rows = subset[subset["model"].eq(model)]
                    pair_level = (
                        model_rows.groupby(
                            ["init_pair", "layer_position"], as_index=False
                        )
                        .agg(
                            relative_depth=("relative_depth", "mean"),
                            similarity=(metric, "mean"),
                        )
                        .sort_values(["init_pair", "layer_position"])
                    )
                    pair_counts = pair_level.groupby("layer_position").size()
                    if set(pair_counts) != {3}:
                        raise ValueError(
                            f"Expected three initialization pairs per layer for "
                            f"{dataset}, {comparison}, {probe_type}, {model}."
                        )
                    color = MODEL_COLORS[model]
                    for _, pair_rows in pair_level.groupby("init_pair", sort=True):
                        axis.plot(
                            pair_rows["relative_depth"],
                            pair_rows["similarity"],
                            color=color,
                            linewidth=0.55,
                            alpha=0.22,
                        )
                    summary = (
                        pair_level.groupby("layer_position", as_index=False)
                        .agg(
                            relative_depth=("relative_depth", "mean"),
                            similarity=("similarity", "mean"),
                        )
                        .sort_values("layer_position")
                    )
                    axis.plot(
                        summary["relative_depth"],
                        summary["similarity"],
                        color=color,
                        linestyle=MODEL_LINESTYLES[model],
                        marker=MODEL_MARKERS[model],
                        markersize=2.3,
                        linewidth=1.25,
                    )
                if row_index == 0:
                    axis.set_title(PROBE_LABELS[probe_type], fontweight="bold")
                axis.set_xlim(0, 1.03)
                axis.set_ylim(0, 1.02)
                axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
                axis.set_yticks(np.linspace(0, 1, 6))
                base.clean_axis(axis)
                base.panel_label(
                    axis,
                    "ABCDEF"[row_index * len(PROBE_ORDER) + column_index],
                    x=-0.18,
                )
            axes[row_index, -1].text(
                1.08,
                0.5,
                COMPARISONS[comparison],
                transform=axes[row_index, -1].transAxes,
                rotation=-90,
                ha="center",
                va="center",
                fontweight="bold",
            )

        dataset_label = DATASET_LABELS[dataset].replace("\n", " ")
        title = dataset_label
        fig.suptitle(title, y=0.99)
        fig.legend(
            handles=base.model_legend_handles(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=4,
            frameon=False,
        )
        fig.supxlabel("Relative layer depth", y=0.018)
        fig.supylabel(metric_label, x=0.015)
        fig.subplots_adjust(
            left=0.08,
            right=0.95,
            top=0.82,
            bottom=0.10,
            wspace=0.16,
            hspace=0.22,
        )
        paths.append(
            save_pdf(
                fig,
                output_dir / "by_dataset" / dataset,
                f"paper_{metric}_initialization_reliability_by_depth",
                title,
            )
        )
    return paths


def _target_legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="#333333",
            linestyle="",
            markersize=4.5,
            label=label,
        )
        for label, marker in (("GT-GT", "o"), ("Out-Out", "^"))
    ]


def _model_color_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model],
            linewidth=2,
            label=MODEL_LABELS[model],
        )
        for model in MODEL_ORDER
    ]


def plot_summary(frame: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.0), sharex=True, sharey=True)
    model_offsets = dict(zip(MODEL_ORDER, np.linspace(-0.27, 0.27, len(MODEL_ORDER))))
    target_specs = {
        "gt_gt_different_initialization": ("o", -0.025),
        "output_output_different_initialization": ("^", 0.025),
    }
    panel_names = iter("ABCD")
    for row_index, (metric, metric_label) in enumerate(METRICS.items()):
        for column_index, (scope, datasets) in enumerate(SCOPES.items()):
            axis = axes[row_index, column_index]
            subset = frame[frame["dataset"].isin(datasets)]
            pair_level = (
                subset.groupby(
                    ["comparison_type", "init_pair", "model", "probe_type"],
                    as_index=False,
                )[metric]
                .mean()
            )
            for probe_index, probe_type in enumerate(PROBE_ORDER):
                for model in MODEL_ORDER:
                    for comparison, (marker, target_offset) in target_specs.items():
                        values = pair_level.loc[
                            pair_level["comparison_type"].eq(comparison)
                            & pair_level["model"].eq(model)
                            & pair_level["probe_type"].eq(probe_type),
                            metric,
                        ].to_numpy()
                        if len(values) != 3:
                            raise ValueError("Expected three pair-aggregated similarities.")
                        x = probe_index + model_offsets[model] + target_offset
                        axis.vlines(
                            x,
                            values.min(),
                            values.max(),
                            color=MODEL_COLORS[model],
                            linewidth=0.7,
                            alpha=0.8,
                        )
                        axis.scatter(
                            x + np.linspace(-0.012, 0.012, 3),
                            values,
                            s=8,
                            facecolors="white",
                            edgecolors=MODEL_COLORS[model],
                            linewidths=0.45,
                            zorder=3,
                        )
                        axis.scatter(
                            x,
                            values.mean(),
                            s=23,
                            color=MODEL_COLORS[model],
                            marker=marker,
                            edgecolors="white",
                            linewidths=0.45,
                            zorder=4,
                        )
            if row_index == 0:
                axis.set_title(scope, fontweight="bold")
            axis.set_xlim(-0.55, len(PROBE_ORDER) - 0.45)
            axis.set_ylim(0, 1.02)
            axis.set_xticks(range(len(PROBE_ORDER)))
            axis.set_xticklabels([PROBE_LABELS[probe] for probe in PROBE_ORDER])
            axis.set_yticks(np.linspace(0, 1, 6))
            base.clean_axis(axis)
            base.panel_label(axis, next(panel_names), x=0.02)
        axes[row_index, -1].text(
            1.08,
            0.5,
            metric_label,
            transform=axes[row_index, -1].transAxes,
            rotation=-90,
            ha="center",
            va="center",
            fontweight="bold",
        )
    title = "Initialization-only weight-space reliability"
    fig.suptitle(title, y=0.99)
    fig.legend(
        handles=_model_color_handles() + _target_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=6,
        frameon=False,
    )
    fig.supylabel("Similarity", x=0.015)
    fig.subplots_adjust(
        left=0.085,
        right=0.95,
        top=0.84,
        bottom=0.10,
        wspace=0.14,
        hspace=0.20,
    )
    return save_pdf(fig, output_dir, "paper_initialization_reliability_summary", title)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairwise", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    base.configure_style()
    frame = load_pairwise(args.pairwise)
    paths = [plot_depth(frame, metric, args.out_dir) for metric in METRICS]
    for metric in METRICS:
        paths.extend(plot_depth_by_dataset(frame, metric, args.out_dir))
    paths.append(plot_summary(frame, args.out_dir))
    record_figures_in_manifest(args.out_dir, paths)
    print(f"Generated {len(paths)} publication PDFs in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
