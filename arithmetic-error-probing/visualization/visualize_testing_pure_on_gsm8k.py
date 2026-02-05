'''
Fixed visualization script for GSM8K probe and error detector results
Usage:
python -m visualization.visualize_testing_pure_on_gsm8k --probe_results <test results of probes> \
                                  --error_results <test results of error detectors> \
                                  --output_folder <output folder>
'''


import matplotlib.pyplot as plt
import numpy as np
import os
import json
import seaborn as sns
import argparse
from matplotlib.gridspec import GridSpec

# Global font settings - extremely large fonts for LaTeX visibility
plt.rcParams.update({
    'font.size': 40,             # Base font size
    'axes.titlesize': 60,        # Axes title
    'axes.labelsize': 52,        # Axes labels
    'xtick.labelsize': 40,       # X-axis tick labels
    'ytick.labelsize': 40,       # Y-axis tick labels
    'legend.fontsize': 48,       # Legend
    'figure.titlesize': 64       # Figure title
})

def load_probe_results(probe_json_path):
    """Load probe results from JSON file with improved error handling"""
    try:
        with open(probe_json_path, 'r') as f:
            data = json.load(f)
            
        if not data:
            print(f"Warning: No data found in {probe_json_path}")
            return {}
            
        print(f"Successfully loaded probe results from {probe_json_path}")
        
        # Debug: Print the structure of loaded data
        print("Probe data structure:")
        for probe_type in data:
            print(f"  {probe_type}:")
            for target_type in data[probe_type]:
                if isinstance(data[probe_type][target_type], dict) and "layer_results" in data[probe_type][target_type]:
                    layer_results = data[probe_type][target_type]["layer_results"]
                    print(f"    {target_type}: {len(layer_results) if layer_results else 0} layers")
                    if layer_results:
                        print(f"      Sample: {layer_results[0]}")
                else:
                    print(f"    {target_type}: Legacy format or no layer_results")
        
        return data
    except Exception as e:
        print(f"Error loading probe results from {probe_json_path}: {e}")
        return {}

def load_error_detector_results(error_json_path):
    """Load error detector results from JSON file with improved error handling"""
    try:
        with open(error_json_path, 'r') as f:
            data = json.load(f)
            
        if not data:
            print(f"Warning: No data found in {error_json_path}")
            return {}
        
        print(f"Successfully loaded error detector results from {error_json_path}")
        
        # Debug: Print the structure of loaded data
        print("Error detector data structure:")
        for detector_type in data:
            if isinstance(data[detector_type], dict) and "layer_results" in data[detector_type]:
                layer_results = data[detector_type]["layer_results"]
                print(f"  {detector_type}: {len(layer_results) if layer_results else 0} layers")
                if layer_results:
                    print(f"    Sample: {layer_results[0]}")
            else:
                print(f"  {detector_type}: Legacy format or no layer_results")
            
        return data
    except Exception as e:
        print(f"Error loading error detector results from {error_json_path}: {e}")
        return {}

def extract_layer_data(data_points, data_type="probe"):
    """
    Extract layer indices and values from data points, handling multiple formats
    
    Args:
        data_points: The data to extract from
        data_type: "probe" for probe data, "error" for error detector data
    
    Returns:
        tuple: (layers, values) where values depend on data_type
    """
    if not data_points:
        return None, None
    
    # Handle different data structures
    if isinstance(data_points, list) and len(data_points) > 0:
        first_item = data_points[0]
        
        if isinstance(first_item, dict):
            # New format: [{"layer": 0, "accuracy": 0.8, ...}, ...]
            sorted_results = sorted(data_points, key=lambda x: x["layer"])
            layers = [point["layer"] for point in sorted_results]
            
            if data_type == "probe":
                values = [point["accuracy"] for point in sorted_results]
            elif data_type == "error":
                # Return accuracy for error detectors
                values = [point["accuracy"] for point in sorted_results]
            else:
                # For specific metrics
                values = [point.get(data_type, 0) for point in sorted_results]
                
            return layers, values
            
        elif isinstance(first_item, (list, tuple)) and len(first_item) >= 2:
            # Legacy format: [(layer, accuracy), ...] or [(accuracy, precision, recall, f1, detector), ...]
            if data_type == "probe":
                # Format: [(layer, accuracy), ...]
                sorted_results = sorted(data_points, key=lambda x: x[0])
                layers = [point[0] for point in sorted_results]
                values = [point[1] for point in sorted_results]
            else:
                # Error detector legacy format
                layers = list(range(len(data_points)))
                if data_type == "accuracy":
                    values = [item[0] for item in data_points]
                elif data_type == "precision":
                    values = [item[1] for item in data_points]
                elif data_type == "recall":
                    values = [item[2] for item in data_points]
                elif data_type == "f1":
                    values = [item[3] for item in data_points]
                else:
                    values = [item[0] for item in data_points]  # Default to accuracy
                    
            return layers, values
            
        elif isinstance(first_item, (int, float)):
            # Format: [accuracy1, accuracy2, ...]
            layers = list(range(len(data_points)))
            values = data_points
            return layers, values
    
    return None, None

def visualize_probe_accuracy(probe_results, output_dir):
    """Visualize probe accuracy across layers for different probe types and targets"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("deep")
    
    standard_figsize = (12, 10)
    
    # Define markers and linestyles for consistency
    markers = ['o', 's', 'D', '^']
    linestyles = ['-', '--', '-.', ':']
    
    # Define friendly names for each probe type
    probe_names = {
        "linear": "Linear",
        "mlp": "MLP", 
        "circular": "Circular",
        "logistic": "Logistic"
    }
    
    # Process probe results by target
    for target_name, target_friendly_name in {"gt_probe": "Ground Truth", "output_probe": "Model Output"}.items():
        fig, ax = plt.subplots(figsize=standard_figsize)
        
        has_data = False
        majority_baseline = None
        
        # Plot each probe type
        for i, probe_type in enumerate(["circular", "linear", "mlp", "logistic"]):
            if probe_type in probe_results and target_name in probe_results[probe_type]:
                probe_data = probe_results[probe_type][target_name]
                
                # Extract data and baseline info
                if isinstance(probe_data, dict) and "layer_results" in probe_data:
                    data_points = probe_data["layer_results"]
                    if majority_baseline is None:
                        majority_baseline = probe_data.get("majority_baseline", 0.1)
                else:
                    # Legacy format
                    data_points = probe_data
                    if majority_baseline is None:
                        majority_baseline = 0.1
                
                # Extract layer data
                layers, accuracies = extract_layer_data(data_points, "probe")
                
                if layers is not None and accuracies is not None:
                    has_data = True
                    ax.plot(layers, accuracies, label=probe_names[probe_type], 
                          marker=markers[i % len(markers)],
                          markersize=12,
                          linestyle=linestyles[i % len(linestyles)], 
                          linewidth=3.0)
        
        if has_data:
            # Add majority baseline line
            if majority_baseline is not None:
                ax.axhline(y=majority_baseline, color='black', linestyle='--', 
                          linewidth=3.0, alpha=0.8)
            
            ax.set_title(f"Probe Accuracy on {target_friendly_name}", fontsize=36, pad=20)
            ax.set_xlabel("Layer Index", fontsize=32)
            ax.set_ylabel("Accuracy", fontsize=32)
            
            ax.set_ylim(0, 1.0)
            ax.set_yticks(np.arange(0, 1.1, 0.1))
            
            ax.tick_params(axis='both', which='major', labelsize=28, length=8, width=2)
            ax.legend(fontsize=30, handlelength=3)
            ax.grid(True, linewidth=1.5)
            
            plt.tight_layout()
            output_file = os.path.join(output_dir, f"probe_accuracy_{target_name}(pure_on_gsm8k).pdf")
            plt.savefig(output_file, bbox_inches='tight')
            print(f"Saved plot to {output_file}")
            
            plt.close(fig)
        else:
            print(f"No data available for target {target_name}, skipping visualization")
            plt.close(fig)

def visualize_error_detector_metrics(error_results, output_dir):
    """Visualize error detector metrics (accuracy, precision, recall, f1) across layers"""
    os.makedirs(output_dir, exist_ok=True)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("deep")
    
    standard_figsize = (12, 10)
    
    markers = ['o', 's', 'D', '^', 'X']
    linestyles = ['-', '--', '-.', ':', '-']
    
    detector_names = {
        "logistic_seperately": "Logistic (Separate)",
        "mlp": "MLP (Joint)",
        "mlp_seperately": "MLP (Separate)",
        "circular_seperately": "Circular (Separate)",
        "circular_jointly": "Circular (Joint)"
    }
    
    error_detector_colors = sns.color_palette("Set2", 5)
    
    metrics = [
        ("accuracy", "Error Detector Accuracy"), 
        ("precision", "Error Detector Precision"),
        ("recall", "Error Detector Recall"),
        ("f1", "Error Detector F1-Score")
    ]
    
    for metric_name, title_text in metrics:
        fig, ax = plt.subplots(figsize=standard_figsize)
        
        has_data = False
        majority_baseline = None
        
        for i, detector_type in enumerate(detector_names.keys()):
            if detector_type in error_results:
                detector_data = error_results[detector_type]
                
                # Extract data and baseline info
                if isinstance(detector_data, dict) and "layer_results" in detector_data:
                    data_points = detector_data["layer_results"]
                    if majority_baseline is None and metric_name == "accuracy":
                        majority_baseline = detector_data.get("majority_baseline", 0.5)
                else:
                    # Legacy format
                    data_points = detector_data
                    if majority_baseline is None and metric_name == "accuracy":
                        majority_baseline = 0.5
                
                # Extract layer data for this metric
                layers, values = extract_layer_data(data_points, metric_name)
                
                if layers is not None and values is not None:
                    has_data = True
                    ax.plot(layers, values, label=detector_names[detector_type], 
                           marker=markers[i % len(markers)],
                           markersize=12,
                           linestyle=linestyles[i % len(linestyles)], 
                           linewidth=3.0,
                           color=error_detector_colors[i])
        
        if has_data:
            # Add baseline lines
            if metric_name == "accuracy" and majority_baseline is not None:
                ax.axhline(y=majority_baseline, color='black', linestyle='--', 
                          linewidth=3.0, alpha=0.8)
            
            ax.set_title(f"{title_text}", fontsize=36, pad=20)
            ax.set_xlabel("Layer Index", fontsize=32)
            ax.set_ylabel(title_text.split(" ")[-1], fontsize=32)
            
            ax.set_ylim(0, 1.0)
            ax.set_yticks(np.arange(0, 1.1, 0.1))
            
            ax.tick_params(axis='both', which='major', labelsize=28, length=8, width=2)
            ax.legend(fontsize=30, handlelength=3)
            ax.grid(True, linewidth=1.5)
            
            plt.tight_layout()
            output_file = os.path.join(output_dir, f"error_detector_{metric_name}(pure_on_gsm8k).pdf")
            plt.savefig(output_file, bbox_inches='tight')
            print(f"Saved plot to {output_file}")
        else:
            print(f"No data available for metric {metric_name}, skipping visualization")
            
        plt.close(fig)

def print_last_layer_metrics(error_results):
    """Print accuracy, precision, and recall for each error detector at the last layer"""
    print("\n=== Error Detector Performance at Last Layer (Digit 3) ===")
    print("{:<20} {:<10} {:<10} {:<10} {:<10} {:<15}".format(
        "Detector Type", "Accuracy", "Precision", "Recall", "F1-Score", "Majority Base"))
    print("-" * 80)
    
    detector_names = {
        "logistic_seperately": "Logistic (Separate)",
        "mlp": "MLP (Joint)",
        "mlp_seperately": "MLP (Separate)",
        "circular_seperately": "Circular (Separate)",
        "circular_jointly": "Circular (Joint)"
    }
    
    for detector_type, friendly_name in detector_names.items():
        if detector_type in error_results:
            detector_data = error_results[detector_type]
            
            # Extract data and baseline info
            if isinstance(detector_data, dict) and "layer_results" in detector_data:
                data_points = detector_data["layer_results"]
                majority_baseline = detector_data.get("majority_baseline", 0.5)
            else:
                data_points = detector_data
                majority_baseline = 0.5
            
            if data_points:
                # Get last layer data
                if isinstance(data_points, list) and len(data_points) > 0:
                    if isinstance(data_points[0], dict):
                        # New format
                        sorted_data = sorted(data_points, key=lambda x: x["layer"])
                        last_layer_data = sorted_data[-1]
                        
                        accuracy = last_layer_data["accuracy"]
                        precision = last_layer_data["precision"]
                        recall = last_layer_data["recall"]
                        f1 = last_layer_data["f1"]
                    else:
                        # Legacy format
                        last_layer_data = data_points[-1]
                        accuracy = last_layer_data[0]
                        precision = last_layer_data[1]
                        recall = last_layer_data[2] 
                        f1 = last_layer_data[3]
                    
                    print("{:<20} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f} {:<15.4f}".format(
                        friendly_name, accuracy, precision, recall, f1, majority_baseline))
                else:
                    print("{:<20} {:<10} {:<10} {:<10} {:<10} {:<15}".format(
                        friendly_name, "N/A", "N/A", "N/A", "N/A", "N/A"))
            else:
                print("{:<20} {:<10} {:<10} {:<10} {:<10} {:<15}".format(
                    friendly_name, "N/A", "N/A", "N/A", "N/A", "N/A"))
        else:
            print("{:<20} {:<10} {:<10} {:<10} {:<10} {:<15}".format(
                friendly_name, "N/A", "N/A", "N/A", "N/A", "N/A"))
    
    print("=" * 80)

def create_three_subplot_comparison(probe_results, error_results, output_dir):
    """Create a horizontal arrangement of three subplots"""
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig = plt.figure(figsize=(36, 10))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    
    probe_types = ["circular", "linear", "mlp", "logistic"]
    probe_names = {
        "linear": "Linear",
        "mlp": "MLP",
        "circular": "Circular",
        "logistic": "Logistic"
    }
    
    markers = ['o', 's', 'D', '^']
    linestyles = ['-', '--', '-.', ':']
    
    probe_colors = sns.color_palette("deep", len(probe_types))
    error_detector_colors = sns.color_palette("Set2", 5)
    
    output_probe_baseline = None
    gt_probe_baseline = None
    error_detector_baseline = None
    
    # Plot Model Prediction probes (left subplot)
    for i, probe_type in enumerate(probe_types):
        if probe_type in probe_results and "output_probe" in probe_results[probe_type]:
            probe_data = probe_results[probe_type]["output_probe"]
            
            if isinstance(probe_data, dict) and "layer_results" in probe_data:
                data_points = probe_data["layer_results"]
                if output_probe_baseline is None:
                    output_probe_baseline = probe_data.get("majority_baseline", 0.1)
            else:
                data_points = probe_data
                if output_probe_baseline is None:
                    output_probe_baseline = 0.1
            
            layers, accuracies = extract_layer_data(data_points, "probe")
            
            if layers is not None and accuracies is not None:
                ax1.plot(layers, accuracies, 
                       label=probe_names[probe_type],
                       marker=markers[i % len(markers)], 
                       markersize=14,
                       linestyle=linestyles[i % len(linestyles)], 
                       linewidth=4.0,
                       color=probe_colors[i])
    
    if output_probe_baseline is not None:
        ax1.axhline(y=output_probe_baseline, color='black', linestyle='--', 
                   linewidth=3.0, alpha=0.8)
    
    # Plot Ground Truth probes (middle subplot)
    for i, probe_type in enumerate(probe_types):
        if probe_type in probe_results and "gt_probe" in probe_results[probe_type]:
            probe_data = probe_results[probe_type]["gt_probe"]
            
            if isinstance(probe_data, dict) and "layer_results" in probe_data:
                data_points = probe_data["layer_results"]
                if gt_probe_baseline is None:
                    gt_probe_baseline = probe_data.get("majority_baseline", 0.1)
            else:
                data_points = probe_data
                if gt_probe_baseline is None:
                    gt_probe_baseline = 0.1
            
            layers, accuracies = extract_layer_data(data_points, "probe")
            
            if layers is not None and accuracies is not None:
                ax2.plot(layers, accuracies, 
                       label=probe_names[probe_type],
                       marker=markers[i % len(markers)], 
                       markersize=14,
                       linestyle=linestyles[i % len(linestyles)], 
                       linewidth=4.0,
                       color=probe_colors[i])
    
    if gt_probe_baseline is not None:
        ax2.axhline(y=gt_probe_baseline, color='black', linestyle='--', 
                   linewidth=3.0, alpha=0.8)
    
    # Plot Error Detector accuracy (Right subplot)
    detector_names = {
        "logistic_seperately": "Logistic (Separate)",
        "mlp": "MLP (Joint)",
        "mlp_seperately": "MLP (Separate)",
        "circular_seperately": "Circular (Separate)",
        "circular_jointly": "Circular (Joint)"
    }
    
    for i, detector_type in enumerate(detector_names.keys()):
        if detector_type in error_results:
            detector_data = error_results[detector_type]
            
            if isinstance(detector_data, dict) and "layer_results" in detector_data:
                data_points = detector_data["layer_results"]
                if error_detector_baseline is None:
                    error_detector_baseline = detector_data.get("majority_baseline", 0.5)
            else:
                data_points = detector_data
                if error_detector_baseline is None:
                    error_detector_baseline = 0.5
            
            layers, accuracy_values = extract_layer_data(data_points, "accuracy")
            
            if layers is not None and accuracy_values is not None:
                ax3.plot(layers, accuracy_values, 
                       label=detector_names[detector_type],
                       marker=markers[i % len(markers)], 
                       markersize=14,
                       linestyle=linestyles[i % len(linestyles)], 
                       linewidth=4.0,
                       color=error_detector_colors[i])
    
    if error_detector_baseline is not None:
        ax3.axhline(y=error_detector_baseline, color='red', linestyle='--', 
                   linewidth=3.0, alpha=0.8, label=f'Majority Baseline')
    
    ax3.axhline(y=0.5, color='black', linestyle='--', linewidth=3.0, alpha=0.7, label='Random Chance')
    
    # Set titles and labels
    ax1.set_title("Probe Accuracy on Model Prediction", fontsize=44, pad=20)   
    ax2.set_title("Probe Accuracy on Ground-Truth", fontsize=44, pad=20)   
    ax3.set_title("Error Detector Accuracy", fontsize=44, pad=20)   
    
    for ax in [ax1, ax2, ax3]:
        ax.set_xlabel("Layer Index", fontsize=40)
        ax.set_ylabel("Accuracy", fontsize=40)
        
        ax.set_ylim(0, 1.0)
        ax.set_yticks(np.arange(0, 1.1, 0.1))
        
        ax.tick_params(axis='both', which='major', labelsize=32, length=8, width=2)
        ax.grid(True, linewidth=1.5)

    # Add subplot labels
    label_fontsize = 36
    label_fontweight = 'bold'
    label_color = 'black'
    
    ax1.text(0.5, -0.2, '(a)', transform=ax1.transAxes, fontsize=label_fontsize, 
            fontweight=label_fontweight, color=label_color, va='top', ha='center')
    ax2.text(0.5, -0.2, '(b)', transform=ax2.transAxes, fontsize=label_fontsize, 
            fontweight=label_fontweight, color=label_color, va='top', ha='center')
    ax3.text(0.5, -0.2, '(c)', transform=ax3.transAxes, fontsize=label_fontsize, 
            fontweight=label_fontweight, color=label_color, va='top', ha='center')
    
    # Create legends
    probe_handles, probe_labels = ax1.get_legend_handles_labels()
    detector_handles, detector_labels = ax3.get_legend_handles_labels()
        
    plt.subplots_adjust(bottom=0.5)  
    
    probe_legend = fig.legend(probe_handles, probe_labels, 
                           loc='lower center', bbox_to_anchor=(0.3, -0.3),
                           fontsize=36, ncol=2, title="Probes", title_fontsize=40)
    
    detector_legend = fig.legend(detector_handles, detector_labels, 
                              loc='lower center', bbox_to_anchor=(0.7, -0.3),
                              fontsize=36, ncol=2, title="Error Detectors", title_fontsize=40)
    
    fig.add_artist(probe_legend)
    fig.add_artist(detector_legend)
    
    plt.subplots_adjust(top=0.85, bottom=0.15, left=0.1, right=0.95, wspace=0.25)

    for ax in [ax1, ax2, ax3]:
        pos = ax.get_position()
        new_height = pos.height * 0.95  
        new_bottom = pos.y0 + pos.height - new_height  
        ax.set_position([pos.x0, new_bottom, pos.width, new_height])
    
    # Save figure
    output_file = os.path.join(output_dir, "three_subplot_comparison(pure_on_gsm8k).pdf")
    plt.savefig(output_file, bbox_inches='tight')
    
    output_file_png = os.path.join(output_dir, "three_subplot_comparison(pure_on_gsm8k).png")
    plt.savefig(output_file_png, bbox_inches='tight')
    print(f"Saved three-subplot comparison to {output_file}")
    
    plt.close(fig)
    
    return output_file

def main():
    """Main function to run visualizations"""
    parser = argparse.ArgumentParser(description="Visualize GSM8K probe and error detector performance results")
    parser.add_argument("--probe_results", required=True, help="Path to probe results JSON file")
    parser.add_argument("--error_results", required=True, help="Path to error detector results JSON file")
    parser.add_argument("--output_folder", default="gsm8k_plots_fixed", help="Directory to save plots")
    
    args = parser.parse_args()
    
    print(f"Loading probe results from {args.probe_results}...")
    probe_results = load_probe_results(args.probe_results)
    
    print(f"Loading error detector results from {args.error_results}...")
    error_results = load_error_detector_results(args.error_results)
    
    if not probe_results and not error_results:
        print("No data loaded. Please check your file paths and try again.")
        return
    
    print("\nCreating visualizations...")
    
    # Create probe accuracy visualization
    if probe_results:
        visualize_probe_accuracy(probe_results, args.output_folder)
    
    # Create error detector metric visualizations
    if error_results:
        visualize_error_detector_metrics(error_results, args.output_folder)
        print_last_layer_metrics(error_results)
    
    # Create the three-subplot comparison visualization
    if probe_results or error_results:
        create_three_subplot_comparison(probe_results, error_results, args.output_folder)
    
    print(f"\nAll visualizations saved to {args.output_folder}")

if __name__ == "__main__":
    main()