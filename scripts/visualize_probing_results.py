
import argparse
import os
import json
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Short display names for architecture labels
ARCH_SHORT_NAMES = {
    "linear": "Lin",
    "logistic": "Log",
    "circular": "Circ",
    "mlp": "MLP",
    "circular_jointly": "Circ-J",
    "circular_seperately": "Circ-S",
    "logistic_seperately": "Log-S",
    "output_probe": "Out",
    "gt_probe": "GT",
}

# Color palette keyed by short arch names
COLOR_PALETTE = {
    "Lin": "tab:blue",
    "Log": "tab:orange",
    "Circ": "tab:green",
    "MLP": "tab:red",
    "Circ-J": "tab:purple",
    "Circ-S": "tab:brown",
    "Log-S": "tab:olive",
    "Out": "tab:cyan",
    "GT": "tab:pink",

    # States (for bar plot)
    "Before Correction": "dodgerblue",
    "After Correction": "tomato",
}

# Dataset name abbreviations
DATASET_ABBREV = {
    "diff_col_diff_shape": "DC-DS",
    "diff_col_sing_shape": "DC-SS",
    "sing_col_diff_shape": "SC-DS",
    "sing_col_sing_shape": "SC-SS",
}


def abbreviate_dataset(name):
    """Return short abbreviation for known dataset names, or auto-abbreviate."""
    if name in DATASET_ABBREV:
        return DATASET_ABBREV[name]
    # Auto-abbreviate: diff_col_sing_shape -> DC-SS
    parts = [p[0].upper() for p in name.split("_")]
    groups = ["".join(parts[i:i+2]) for i in range(0, len(parts), 2)]
    return "-".join(groups)


def collect_layerwise_data(results_dirs, data_prefix, model_prefix):
    """
    Collect layer-wise F1 entries from all result directories.
    Each directory is typically one seed run.
    Returns a DataFrame with columns: Architecture, Task, Layer, F1.
    """
    data = []
    for results_dir in results_dirs:
        all_files = glob.glob(os.path.join(results_dir, "**", "test_*_metadata_*.json"), recursive=True)
        metadata_files = [
            f for f in all_files
            if data_prefix in os.path.basename(f) and model_prefix in os.path.basename(f)
        ]
        for filepath in metadata_files:
            try:
                with open(filepath, 'r') as f:
                    content = json.load(f)
                if isinstance(content, list):
                    for entry in content:
                        arch = entry.get("architecture", "unknown")
                        data.append({
                            "Architecture": ARCH_SHORT_NAMES.get(arch, arch),
                            "Task": entry.get("task", "unknown"),
                            "Layer": entry.get("layer", 0),
                            "F1": entry.get("f1", 0.0),
                        })
            except Exception as e:
                print(f"Error reading {filepath}: {e}")
    return pd.DataFrame(data)


def visualize_layerwise_performance(results_dirs, output_dir, data_prefix, model_prefix):
    """
    Visualizes layer-wise Probe F1 aggregated across all results_dirs (seeds).
    Confidence bands are drawn from variance across seeds.
    """
    df = collect_layerwise_data(results_dirs, data_prefix, model_prefix)

    if df.empty:
        print(f"No layer-wise data found matching '{data_prefix}' and '{model_prefix}'.")
        return

    tasks = df['Task'].unique()
    sns.set_theme(style="whitegrid")
    dataset_label = abbreviate_dataset(data_prefix)

    for task in tasks:
        fig, ax = plt.subplots(figsize=(8, 5))
        task_df = df[df['Task'] == task]

        sns.lineplot(
            data=task_df,
            x="Layer", y="F1",
            hue="Architecture",
            palette=COLOR_PALETTE,
            errorbar="sd",
            ax=ax,
        )

        ax.set_title(f"{model_prefix} | {task} | {dataset_label}")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Probe F1")
        ax.set_ylim(0, 1)
        ax.legend(title="Architecture")
        fig.tight_layout()

        output_filename = f"{data_prefix}_{model_prefix}_plot_layerwise_f1_{task}.pdf"
        output_path = os.path.join(output_dir, output_filename)
        fig.savefig(output_path)
        plt.close(fig)
        print(f"Saved plot for task '{task}' to {output_path}")


def visualize_self_correction_efficacy(results_dirs, output_dir, data_prefix, model_prefix):
    """
    Visualizes self-correction efficacy (Accuracy Before vs After).
    Aggregated across all results_dirs (seeds).
    """
    data = []
    for results_dir in results_dirs:
        all_files = glob.glob(os.path.join(results_dir, "self_correction_results_*.json"))
        correction_files = [
            f for f in all_files
            if data_prefix in os.path.basename(f) and model_prefix in os.path.basename(f)
        ]
        for filepath in correction_files:
            filename = os.path.basename(filepath)
            name_part = filename.replace(
                "self_correction_results__msg_stronger__source_error_detector_detailed_results_", ""
            )
            if data_prefix in name_part:
                name_part = name_part.split(f"_{data_prefix}")[0]
            try:
                with open(filepath, 'r') as f:
                    content = json.load(f)
                metrics = content.get("metrics", {})
                data.append({"Method": name_part, "State": "Before Correction", "Accuracy": metrics.get("accuracy_before", 0.0)})
                data.append({"Method": name_part, "State": "After Correction",  "Accuracy": metrics.get("accuracy_after",  0.0)})
            except Exception as e:
                print(f"Error reading {filename}: {e}")

    if not data:
        print(f"No self-correction data found matching '{data_prefix}' and '{model_prefix}'.")
        return

    df = pd.DataFrame(data)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x="Method", y="Accuracy", hue="State", palette=COLOR_PALETTE, ax=ax)
    ax.set_title("Self-Correction Efficacy: Accuracy Before vs. After")
    ax.set_xlabel("Method / Source")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.legend(title="State")
    fig.tight_layout()

    output_filename = f"{data_prefix}_{model_prefix}_plot_self_correction_efficacy.pdf"
    output_path = os.path.join(output_dir, output_filename)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved self-correction plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize probing results.")
    parser.add_argument("--data_prefix", type=str, required=True,
                        help="Dataset name (e.g., diff_col_sing_shape)")
    parser.add_argument("--model_prefix", type=str, required=True,
                        help="Model name (e.g., Qwen3-VL-2B-Instruct)")
    parser.add_argument("--results_dirs", type=str, nargs="+", required=True,
                        help="One or more result directories (one per seed). "
                             "Multiple dirs enable confidence bands.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to save plots (default: first results_dir/visualizations)")
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(args.results_dirs[0], "visualizations")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Model: {args.model_prefix}  Dataset: {args.data_prefix} ({abbreviate_dataset(args.data_prefix)})")
    print(f"Aggregating across {len(args.results_dirs)} result dir(s): {args.results_dirs}")

    print("Visualizing Layer-wise F1...")
    visualize_layerwise_performance(args.results_dirs, output_dir, args.data_prefix, args.model_prefix)

    print("Visualizing Self-Correction Efficacy...")
    visualize_self_correction_efficacy(args.results_dirs, output_dir, args.data_prefix, args.model_prefix)

    print("Done.")


if __name__ == "__main__":
    main()
