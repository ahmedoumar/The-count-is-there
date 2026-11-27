
import argparse
import os
import json
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Define consistent color palette
COLOR_PALETTE = {
    # Architectures
    "mlp": "tab:red",
    "linear": "tab:blue",
    "logistic": "tab:green",
    "circular": "tab:orange",
    "circular_jointly": "tab:purple",
    "circular_seperately": "tab:brown",
    "logistic_seperately": "tab:olive",
    "output_probe": "tab:cyan",
    "gt_probe": "tab:pink",
    
    # States (for bar plot)
    "Before Correction": "dodgerblue",
    "After Correction": "tomato"
}

def visualize_layerwise_performance(results_dir, output_dir, data_prefix, model_prefix):
    """
    Visualizes layer-wise accuracy for different probes and tasks.
    Filters files that contain both data_prefix and model_prefix.
    """
    all_files = glob.glob(os.path.join(results_dir, "test_*_metadata_*.json"))
    # Filter files ensuring both prefixes are present in the basename
    metadata_files = [f for f in all_files if data_prefix in os.path.basename(f) and model_prefix in os.path.basename(f)]
    
    data = []
    for filepath in metadata_files:
        filename = os.path.basename(filepath)
        
        try:
            with open(filepath, 'r') as f:
                content = json.load(f)
            
            # Warning: The file content is a list of dicts based on previous `head` output
            if isinstance(content, list):
                for entry in content:
                    # entry has 'architecture', 'task', 'layer', 'accuracy', etc.
                    data.append({
                        "Architecture": entry.get("architecture", "unknown"),
                        "Task": entry.get("task", "unknown"),
                        "Layer": entry.get("layer", 0),
                        "Accuracy": entry.get("accuracy", 0.0)
                    })
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue

    if not data:
        print(f"No layer-wise data found matching prefixes '{data_prefix}' and '{model_prefix}'.")
        return

    df = pd.DataFrame(data)
    
    # Generate a plot for each task
    tasks = df['Task'].unique()
    sns.set_theme(style="whitegrid")
    
    for task in tasks:
        plt.figure(figsize=(10, 6))
        task_df = df[df['Task'] == task]
        
        sns.lineplot(data=task_df, x="Layer", y="Accuracy", hue="Architecture", marker="o", palette=COLOR_PALETTE)
        
        plt.title(f"Layer-wise Accuracy for Task: {task}")
        plt.xlabel("Layer Index")
        plt.ylabel("Accuracy")
        plt.ylim(0, 1)
        plt.legend(title="Probe Architecture")
        plt.tight_layout()
        
        # Output filename with prefixes at the beginning
        output_filename = f"{data_prefix}_{model_prefix}_plot_layerwise_accuracy_{task}.pdf"
        output_path = os.path.join(output_dir, output_filename)
        plt.savefig(output_path)
        plt.close()
        print(f"Saved plot per task {task} to {output_path}")

def visualize_self_correction_efficacy(results_dir, output_dir, data_prefix, model_prefix):
    """
    Visualizes self-correction efficacy (Accuracy Before vs After).
    Filters files that contain both data_prefix and model_prefix.
    """
    all_files = glob.glob(os.path.join(results_dir, "self_correction_results_*.json"))
    # Filter files ensuring both prefixes are present in the basename
    correction_files = [f for f in all_files if data_prefix in os.path.basename(f) and model_prefix in os.path.basename(f)]
    
    data = []
    for filepath in correction_files:
        filename = os.path.basename(filepath)
        # Extract method name from filename roughly
        # format: self_correction_results__msg_stronger__source_error_detector_detailed_results_mlp_sing_col_sing_shape_Qwen3-VL-2B-Instruct.json
        # We can just use the architecture name if possible, or a simplified name
        
        name_part = filename.replace("self_correction_results__msg_stronger__source_error_detector_detailed_results_", "")
        # Try to clean up the name part based on the known prefixes if possible, or just default splitting
        # The previous logic split by "_sing_col", but that might depend on data_prefix.
        # Let's try to remove the prefixes from the name to make it cleaner, or just use the whole thing.
        # For robustness, let's just use what's left after stripping the standard prefix, 
        # but maybe we want to strip the data/model prefix from the method name for the plot label?
        # User didn't specify to change label logic, so sticking to original logic but being careful.
        
        # Original logic: name_part.split("_sing_col")[0]
        # Since data_prefix is passed, we might want to split by that if it matches.
        if data_prefix in name_part:
             name_part = name_part.split(f"_{data_prefix}")[0]
        else:
             # Fallback if the prefix isn't exactly as expected in the string flow
             pass

        try:
            with open(filepath, 'r') as f:
                content = json.load(f)
            
            metrics = content.get("metrics", {})
            acc_before = metrics.get("accuracy_before", 0.0)
            acc_after = metrics.get("accuracy_after", 0.0)
            
            data.append({
                "Method": name_part,
                "State": "Before Correction",
                "Accuracy": acc_before
            })
            data.append({
                "Method": name_part,
                "State": "After Correction",
                "Accuracy": acc_after
            })
            
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue

    if not data:
        print(f"No self-correction data found matching prefixes '{data_prefix}' and '{model_prefix}'.")
        return

    df = pd.DataFrame(data)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="Method", y="Accuracy", hue="State", palette=COLOR_PALETTE)
    
    plt.title("Self-Correction Efficacy: Accuracy Before vs. After")
    plt.xlabel("Method / Source")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.legend(title="State")
    plt.tight_layout()
    
    # Output filename with prefixes at the beginning
    output_filename = f"{data_prefix}_{model_prefix}_plot_self_correction_efficacy.pdf"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved self-correction plot to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Visualize probing results.")
    parser.add_argument("--data_prefix", type=str, required=True, help="Prefix for dataset (e.g., sing_col_sing_shape)")
    parser.add_argument("--model_prefix", type=str, required=True, help="Prefix for model (e.g., Qwen3-VL-2B-Instruct)")
    args = parser.parse_args()

    # original: base_dir = "/workspace/Ahmed/arithmetic-error-probing/arithmetic-error-probing"
    base_dir = os.path.dirname(os.path.abspath(__file__))  # scripts/
    results_dir = os.path.join(base_dir, "probing_results")
    output_dir = os.path.join(results_dir, "visualizations")
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Visualizing Results for Data: {args.data_prefix}, Model: {args.model_prefix}")
    
    print("Visualizing Layer-wise Performance...")
    visualize_layerwise_performance(results_dir, output_dir, args.data_prefix, args.model_prefix)
    
    print("Visualizing Self-Correction Efficacy...")
    visualize_self_correction_efficacy(results_dir, output_dir, args.data_prefix, args.model_prefix)
    
    print("Done.")

if __name__ == "__main__":
    main()
