"""
Aggregated visualization across seeds (and optionally datasets) for a single model.
Produces 3 plots: gt_probe, output_probe, error_detector F1 by layer.
Confidence bands come from variance across seeds (and datasets if no filter).
"""

import argparse
import os
import glob
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

ARCH_SHORT_NAMES = {
    "linear": "Lin",
    "logistic": "Log",
    "circular": "Circ",
    "mlp": "MLP",
    "circular_jointly": "Circ-J",
    "circular_seperately": "Circ-S",
    "logistic_seperately": "Log-S",
}

COLOR_PALETTE = {
    "Lin":    "tab:blue",
    "Log":    "tab:orange",
    "Circ":   "tab:green",
    "MLP":    "tab:red",
    "Circ-J": "tab:purple",
    "Circ-S": "tab:brown",
    "Log-S":  "tab:olive",
}

DATASET_ABBREV = {
    "diff_col_diff_shape": "DC-DS",
    "diff_col_sing_shape": "DC-SS",
    "sing_col_diff_shape": "SC-DS",
    "sing_col_sing_shape": "SC-SS",
}

TASK_GROUPS = {
    "gt_probe":       ["gt_probe"],
    "output_probe":   ["output_probe"],
    "error_detector": ["error_detector", "error_detection", "error_detector_jointly"],
}


def abbreviate_dataset(name):
    if name in DATASET_ABBREV:
        return DATASET_ABBREV[name]
    parts = [p[0].upper() for p in name.split("_")]
    groups = ["".join(parts[i:i+2]) for i in range(0, len(parts), 2)]
    return "-".join(groups)


def collect_all_data(results_dirs, model_prefix, data_prefix=None):
    """Collect all layer-wise F1 entries. Optionally filter by data_prefix."""
    rows = []
    for d in results_dirs:
        for filepath in glob.glob(os.path.join(d, "**", "test_*_metadata_*.json"), recursive=True):
            fname = os.path.basename(filepath)
            if model_prefix not in fname:
                continue
            if data_prefix and data_prefix not in fname:
                continue
            try:
                with open(filepath) as f:
                    entries = json.load(f)
                if not isinstance(entries, list):
                    continue
                for e in entries:
                    rows.append({
                        "Architecture": ARCH_SHORT_NAMES.get(e.get("architecture", ""), e.get("architecture", "")),
                        "Task":         e.get("task", "unknown"),
                        "Layer":        e.get("layer", 0),
                        "F1":           e.get("f1", 0.0),
                    })
            except Exception as ex:
                print(f"  Warning: could not read {filepath}: {ex}")
    return pd.DataFrame(rows)


def plot_task_group(df, task_labels, group_name, title, output_dir, filename_prefix):
    task_df = df[df["Task"].isin(task_labels)]
    if task_df.empty:
        print(f"  No data for task group '{group_name}', skipping.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.set_theme(style="whitegrid")

    present_archs = [a for a in COLOR_PALETTE if a in task_df["Architecture"].unique()]
    palette = {k: COLOR_PALETTE[k] for k in present_archs}

    sns.lineplot(
        data=task_df,
        x="Layer", y="F1",
        hue="Architecture",
        hue_order=present_archs,
        palette=palette,
        errorbar="sd",
        ax=ax,
    )

    ax.set_title(title)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe F1")
    ax.set_ylim(0, 1)
    ax.legend(title="Architecture")
    fig.tight_layout()

    out_path = os.path.join(output_dir, f"{filename_prefix}_{group_name}.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Aggregated layer-wise visualization across seeds.")
    parser.add_argument("--model_prefix", required=True,
                        help="Model name tag (e.g. Qwen3-VL-2B-Instruct)")
    parser.add_argument("--results_dirs", nargs="+", required=True,
                        help="Result directories (seed dirs)")
    parser.add_argument("--data_prefix", default=None,
                        help="Optional dataset filter (e.g. diff_col_diff_shape). "
                             "If omitted, aggregates across all datasets.")
    parser.add_argument("--output_dir", default=None,
                        help="Where to save plots")
    args = parser.parse_args()

    output_dir = args.output_dir or f"aggregated_visualizations_{args.model_prefix}"
    os.makedirs(output_dir, exist_ok=True)

    # Build title suffix and filename prefix
    if args.data_prefix:
        dataset_label = abbreviate_dataset(args.data_prefix)
        title_suffix = f" | {dataset_label}"
        filename_prefix = f"{args.model_prefix}_{dataset_label}"
    else:
        title_suffix = " | all datasets"
        filename_prefix = f"{args.model_prefix}_all"

    print(f"Model: {args.model_prefix}  Dataset filter: {args.data_prefix or 'none (all)'}")
    print(f"Aggregating across {len(args.results_dirs)} dir(s)...")

    df = collect_all_data(args.results_dirs, args.model_prefix, args.data_prefix)
    if df.empty:
        print("No data found. Exiting.")
        return

    print(f"Loaded {len(df)} entries covering tasks: {sorted(df['Task'].unique())}")

    for group_name, task_labels in TASK_GROUPS.items():
        title = f"{args.model_prefix} | {group_name}{title_suffix}"
        plot_task_group(df, task_labels, group_name, title, output_dir, filename_prefix)

    print("Done.")


if __name__ == "__main__":
    main()
