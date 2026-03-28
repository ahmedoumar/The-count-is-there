"""
Generates 12 figures (4 datasets × 3 probe types) matching the style in the paper figure:

  For each dataset × {gt_probe, output_probe, error_detector}:
    → One figure with 4 subplots (one per model), arranged in a 1×4 grid.
    → Lines coloured by architecture (Lin / Log / Circ / MLP for probes;
      MLP / Log-S / Circ-J / Circ-S for error detector).
    → Confidence bands = std across seeds.

Output:
    {output_dir}/{dataset_abbrev}_{task_group}.pdf   (e.g. DC-DS_gt_probe.pdf)
    {output_dir}/{dataset_abbrev}_{task_group}.png

Usage:
    conda run -n ml python visualize_12figures.py \
        --base_dir /workspace/counting/cnt/vlm-counting-error-probing \
        --output_dir visualizations_12figures
"""

import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Constants — kept identical to the rest of the codebase
# ---------------------------------------------------------------------------

ARCH_SHORT_NAMES = {
    "linear":               "Lin",
    "logistic":             "Log",
    "circular":             "Circ",
    "mlp":                  "MLP",
    "circular_jointly":     "Circ-J",
    "circular_seperately":  "Circ-S",
    "logistic_seperately":  "Log-S",
}

# Colour palette matches the existing codebase
PROBE_PALETTE = {
    "Lin":   "tab:blue",
    "Log":   "tab:orange",
    "Circ":  "tab:green",
    "MLP":   "tab:red",
}

DETECTOR_PALETTE = {
    "MLP":    "tab:blue",
    "Log-S":  "tab:orange",
    "Circ-J": "tab:green",
    "Circ-S": "tab:red",
}

DATASET_ABBREV = {
    "diff_col_diff_shape": "DC-DS",
    "diff_col_sing_shape": "DC-SS",
    "sing_col_diff_shape": "SC-DS",
    "sing_col_sing_shape": "SC-SS",
    "countbench":          "CB",
}

# Longest first so greedy prefix matching works for dataset parsing
KNOWN_DATASETS = sorted(DATASET_ABBREV.keys(), key=len, reverse=True)

TASK_GROUPS = {
    "gt_probe":       ["gt_probe"],
    "output_probe":   ["output_probe"],
    "error_detector": ["error_detector", "error_detection", "error_detector_jointly"],
}

# Display order for models (left → right in the figure)
MODEL_ORDER = [
    "InternVL2-1B",
    "Qwen3-VL-2B-Instruct",
    "InternVL2-4B",
    "Qwen3-VL-8B-Instruct",
]

# Y-axis label per task group
YLABEL = {
    "gt_probe":       "Probe F1",
    "output_probe":   "Probe F1",
    "error_detector": "Error Detector F1",
}

# Which architectures to show per task group, and in which order
ARCH_ORDER = {
    "gt_probe":       ["Lin", "Log", "Circ", "MLP"],
    "output_probe":   ["Lin", "Log", "Circ", "MLP"],
    "error_detector": ["MLP", "Log-S", "Circ-J", "Circ-S"],
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def parse_model_and_dataset(stem: str):
    """
    Parse filename stem  test_{arch}_metadata_{task}_{dataset}_{model}
    Returns (model, dataset) or (None, None).
    """
    for task_tokens in TASK_GROUPS.values():
        for tok in task_tokens:
            marker = f"_metadata_{tok}_"
            if marker in stem:
                after_task = stem.split(marker, 1)[1]
                for ds in KNOWN_DATASETS:
                    if after_task.startswith(ds + "_"):
                        model = after_task[len(ds) + 1:]
                        return model, ds
                    if after_task == ds:
                        return "unknown", ds
                # fallback
                parts = after_task.rsplit("_", 1)
                return (parts[1], parts[0]) if len(parts) == 2 else ("unknown", after_task)
    return None, None


def collect_all_data(search_dirs: list[str]) -> pd.DataFrame:
    rows = []
    for d in search_dirs:
        pattern = os.path.join(d, "**", "test_*_metadata_*.json")
        for filepath in glob.glob(pattern, recursive=True):
            fname = os.path.basename(filepath)
            stem = fname[: -len(".json")]
            try:
                with open(filepath) as fh:
                    entries = json.load(fh)
                if not isinstance(entries, list) or not entries:
                    continue
                model, dataset = parse_model_and_dataset(stem)
                if model is None:
                    continue
                for e in entries:
                    rows.append({
                        "Model":        model,
                        "Dataset":      dataset,
                        "Architecture": ARCH_SHORT_NAMES.get(
                            e.get("architecture", ""), e.get("architecture", "")
                        ),
                        "Task":         e.get("task", "unknown"),
                        "Layer":        int(e.get("layer", 0)),
                        "F1":           float(e.get("f1", 0.0)),
                    })
            except Exception as ex:
                print(f"  Warning: could not read {filepath}: {ex}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_task_group_for_dataset(
    df_ds: pd.DataFrame,
    dataset_abbrev: str,
    group_name: str,
    task_labels: list[str],
    models: list[str],
    output_dir: str,
) -> None:
    """
    One figure with len(models) subplots — one per model.
    Lines = architecture, bands = std across seeds.
    """
    task_df = df_ds[df_ds["Task"].isin(task_labels)].copy()
    if task_df.empty:
        print(f"  No data for {dataset_abbrev} / {group_name}, skipping.")
        return

    palette = DETECTOR_PALETTE if group_name == "error_detector" else PROBE_PALETTE
    arch_order = ARCH_ORDER[group_name]

    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5), sharey=True)
    if n_models == 1:
        axes = [axes]

    sns.set_theme(style="whitegrid")

    for ax, model in zip(axes, models):
        model_df = task_df[task_df["Model"] == model]
        if model_df.empty:
            ax.set_visible(False)
            continue

        present = [a for a in arch_order if a in model_df["Architecture"].unique()]
        pal = {a: palette[a] for a in present if a in palette}

        sns.lineplot(
            data=model_df,
            x="Layer",
            y="F1",
            hue="Architecture",
            hue_order=present,
            palette=pal,
            errorbar="sd",
            ax=ax,
        )

        ax.set_title(f"{model} | {group_name} | {dataset_abbrev}", fontsize=10)
        ax.set_xlabel("Layer", fontsize=9)
        ax.set_ylabel(YLABEL[group_name] if ax is axes[0] else "", fontsize=9)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=8)

        # Legend: only on the first subplot, or wherever there is data
        legend = ax.get_legend()
        if legend is not None:
            if ax is not axes[0]:
                legend.remove()
            else:
                legend.set_title("Architecture")
                for text in legend.get_texts():
                    text.set_fontsize(8)
                legend.get_title().set_fontsize(9)

    fig.tight_layout()

    stem = f"{dataset_abbrev}_{group_name}"
    for ext in ("pdf", "png"):
        out = os.path.join(output_dir, f"{stem}.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=150)
        print(f"  Saved: {out}")

    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 12 figures (4 datasets × 3 probe types) matching the paper figure style."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--base_dir",
        help="Parent directory containing all probing_results_* folders.",
    )
    group.add_argument(
        "--results_dirs", nargs="+",
        help="Explicit list of result directories to search.",
    )
    parser.add_argument(
        "--output_dir", default="visualizations_12figures",
        help="Where to save the 12 figures (default: visualizations_12figures).",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    search_dirs = [args.base_dir] if args.base_dir else args.results_dirs
    print(f"Scanning: {search_dirs[0] if len(search_dirs) == 1 else search_dirs}")

    df = collect_all_data(search_dirs)
    if df.empty:
        print("No data found. Check paths and file naming conventions.")
        return

    found_models   = df["Model"].unique().tolist()
    found_datasets = sorted(df["Dataset"].unique())
    found_tasks    = sorted(df["Task"].unique())
    print(
        f"Loaded {len(df)} entries | "
        f"models: {sorted(found_models)} | "
        f"datasets: {found_datasets} | "
        f"tasks: {found_tasks}"
    )

    # Use preferred order; fall back to whatever was found
    models = [m for m in MODEL_ORDER if m in found_models]
    models += [m for m in found_models if m not in models]

    total = 0
    for dataset in found_datasets:
        abbrev = DATASET_ABBREV.get(dataset, dataset)
        df_ds = df[df["Dataset"] == dataset]
        print(f"\nDataset: {dataset}  ({abbrev})")
        for group_name, task_labels in TASK_GROUPS.items():
            plot_task_group_for_dataset(
                df_ds, abbrev, group_name, task_labels, models, args.output_dir
            )
            total += 1

    print(f"\nDone — {total} figures written to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
