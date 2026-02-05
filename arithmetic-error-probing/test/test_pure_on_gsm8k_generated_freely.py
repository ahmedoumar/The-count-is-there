"""
python -m test.test_pure_on_gsm8k_generated_freely \
<folder containing the trained probes> \
<path to the activation file> \
<model name>
"""


import torch
import sys
import os
import model as model
sys.modules['model'] = model
from model import (
    train_circular_probe, test_probe_circular,
    train_ridge_probe, test_probe_ridge,
    train_mlp_probe, test_probe_mlp,
    train_logistic_probe, test_probe_logistic,
    train_logistic_error_detector_seperately,
    test_logistic_error_detector_seperately,
    train_mlp_error_detector,
    train_mlp_error_detector_seperately,
    test_mlp_error_detector,
    test_mlp_error_detector_seperately,
    train_circular_error_detector_seperately,
    train_circular_error_detector_jointly,
    test_circular_error_detector_seperately,
    test_circular_error_detector_jointly
)
from tqdm import tqdm
from transformers import AutoConfig
import random
import json
from utils import random_select_tuples, seed_everything, get_digit

def load_gsm8k_activations(activation_path, device="cuda"):
    """Load GSM8K activations from our generated file"""
    print(f"Loading activations from {activation_path}")
    
    # Load activations
    activations_data = torch.load(activation_path, map_location=torch.device(device))
    
    # Load sample info (assuming it's in the same directory)
    info_path = activation_path.replace("_addition_activations_by_target_digit.pt", "_addition_sample_info.pt")
    if os.path.exists(info_path):
        sample_info = torch.load(info_path, map_location=torch.device(device))
        print(f"Loaded sample info from {info_path}")
    else:
        print(f"Warning: Sample info file not found at {info_path}")
        sample_info = {}
    
    print(f"Loaded {len(activations_data)} activation samples")
    
    # activations_data format: {(target_digit, is_correct, i): hidden_states_tuple}
    # sample_info format: {(target_digit, is_correct, i): info_dict}
    
    return activations_data, sample_info

def prepare_balanced_test_samples(sample_info, target_type="both"):
    """
    Prepare balanced test samples
    target_type: "correct", "wrong", or "both"
    """
    correct_by_digit = {i: [] for i in range(10)}
    wrong_by_digit = {i: [] for i in range(10)}
    
    for sample_key, info in sample_info.items():
        target_digit = info['target_digit']
        is_correct = info['is_correct']
        
        if is_correct:
            correct_by_digit[target_digit].append(sample_key)
        else:
            wrong_by_digit[target_digit].append(sample_key)
    
    # Print distribution
    print("Data distribution by target digit:")
    for digit in range(10):
        print(f"  Digit {digit}: {len(correct_by_digit[digit])} correct, {len(wrong_by_digit[digit])} wrong")
    
    # Create balanced samples
    test_samples = []
    
    if target_type in ["correct", "both"]:
        for digit in range(10):
            if correct_by_digit[digit]:
                # Take up to 50 samples per digit for correct
                sample_count = min(50, len(correct_by_digit[digit]))
                test_samples.extend(random.sample(correct_by_digit[digit], sample_count))
    
    if target_type in ["wrong", "both"]:
        for digit in range(10):
            if wrong_by_digit[digit]:
                # Take up to 50 samples per digit for wrong
                sample_count = min(50, len(wrong_by_digit[digit]))
                test_samples.extend(random.sample(wrong_by_digit[digit], sample_count))
    
    random.shuffle(test_samples)
    print(f"Created balanced test set with {len(test_samples)} samples")
    
    return test_samples

def test_regular_probes(probes_folder, activations, sample_info, model_name, device="cuda"):
    """Test regular probes (gt_probe, output_probe, etc.)"""
    target_digit_index = "start"
    
    probe_types = ["linear", "mlp", "circular", "logistic"]
    probe_targets = {
        "output_probe": lambda info: get_digit(info['model_result'], target_digit_index),
        "gt_probe": lambda info: get_digit(info['expected_result'], target_digit_index)
    }
    
    test_functions = {
        "linear": test_probe_ridge,
        "mlp": test_probe_mlp, 
        "circular": test_probe_circular,
        "logistic": test_probe_logistic
    }
    
    # Prepare test samples (use both correct and wrong for regular probes)
    test_samples = prepare_balanced_test_samples(sample_info, target_type="both")
    
    results = {}
    
    # Get model configuration for layer info
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = getattr(config, "num_hidden_layers")
    print(f"Number of layers: {num_layers}")
    
    # Determine start layer
    sample_key = next(iter(activations))
    if len(activations[sample_key]) == num_layers + 1:
        start_layer = 1
    else:
        start_layer = 0
    
    for probe_type in probe_types:
        results[probe_type] = {}
        probe_type_folder = os.path.join(probes_folder, probe_type)
        
        if not os.path.exists(probe_type_folder):
            print(f"Probe folder {probe_type_folder} not found, skipping...")
            continue
        
        for probe_target_name, target_function in probe_targets.items():
            probe_path = os.path.join(probe_type_folder, f"{probe_target_name}_digitstart")
            
            if not os.path.exists(probe_path):
                print(f"Probe not found at {probe_path}, skipping...")
                continue
            
            print(f"\n===== Testing {probe_type} {probe_target_name} =====")
            
            # Load trained probes
            trained_probes = torch.load(probe_path, map_location=torch.device(device))
            results[probe_type][probe_target_name] = []
            
            # Test each layer
            for layer_idx, (_, trained_probe) in enumerate(trained_probes):
                if layer_idx >= num_layers:
                    continue
                
                print(f"\n--- Testing on layer {layer_idx} ---")
                
                # Prepare test data for this layer
                X = []
                Y = []
                
                for sample_key in test_samples:
                    if sample_key in activations and layer_idx + start_layer < len(activations[sample_key]):
                        # Get hidden state from the layer
                        x = activations[sample_key][layer_idx + start_layer][0][-1]
                        X.append(x)
                        
                        # Get target value
                        info = sample_info[sample_key]
                        target_value = target_function(info)
                        Y.append(torch.tensor(target_value))
                
                if not X or not Y:
                    print(f"No valid data for layer {layer_idx}, skipping...")
                    continue
                
                # Convert to tensors
                X = torch.stack(X).to(device)
                Y = torch.stack(Y).to(device)
                
                # Test the probe
                accuracy = test_functions[probe_type](X, Y, trained_probe)
                print(f"Accuracy of {probe_type} {probe_target_name} on layer {layer_idx}: {accuracy:.4f}")
                results[probe_type][probe_target_name].append((layer_idx, accuracy))
    
    return results

def test_error_detectors(probes_folder, activations, sample_info, model_name, device="cuda"):
    """Test error detection probes"""
    target_digit_index = "start"
    
    error_detector_types = ["logistic_seperately", "mlp", "mlp_seperately", "circular_seperately", "circular_jointly"]
    
    test_error_detector_function = {
        "logistic_seperately": test_logistic_error_detector_seperately,
        "mlp": test_mlp_error_detector,
        "mlp_seperately": test_mlp_error_detector_seperately,
        "circular_seperately": test_circular_error_detector_seperately,
        "circular_jointly": test_circular_error_detector_jointly
    }
    
    # Prepare test samples (use both correct and wrong for error detection)
    test_samples = prepare_balanced_test_samples(sample_info, target_type="both")
    
    error_results = {}
    
    # Get model configuration for layer info
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = getattr(config, "num_hidden_layers")
    
    # Determine start layer
    sample_key = next(iter(activations))
    if len(activations[sample_key]) == num_layers + 1:
        start_layer = 1
    else:
        start_layer = 0
    
    for detector_type in error_detector_types:
        error_results[detector_type] = []
        error_detector_path = os.path.join(probes_folder, "error_detectors", f"{detector_type}_digit{target_digit_index}")
        
        if not os.path.exists(error_detector_path):
            print(f"Error detector not found at {error_detector_path}, skipping...")
            continue
        
        print(f"\n===== Testing {detector_type} error detector =====")
        
        # Load trained detectors
        trained_detectors = torch.load(error_detector_path, map_location=torch.device(device))
        
        # Test each layer
        for layer_idx, (_, _, _, _, trained_detector) in enumerate(trained_detectors):
            if layer_idx >= num_layers:
                continue
            
            print(f"\n--- Testing error detector on layer {layer_idx} ---")
            
            # Prepare test data for error detection
            X = []
            Y = []  # Binary: 1 if correct, 0 if wrong
            Y_model = []  # Model's digit prediction
            Y_true = []  # True digit
            
            for sample_key in test_samples:
                if sample_key in activations and layer_idx + start_layer < len(activations[sample_key]):
                    # Get hidden state from the layer
                    x = activations[sample_key][layer_idx + start_layer][0][-1]
                    X.append(x)
                    
                    # Get target values from sample info
                    info = sample_info[sample_key]
                    
                    model_digit = get_digit(info['model_result'], target_digit_index)
                    true_digit = get_digit(info['expected_result'], target_digit_index)
                    
                    # Binary label: 1 if correct, 0 if wrong
                    is_correct = info['is_correct']
                    Y.append(torch.tensor(1 if is_correct else 0))
                    
                    # Store digits for separate detectors
                    Y_model.append(torch.tensor(model_digit))
                    Y_true.append(torch.tensor(true_digit))
            
            if not X:
                print(f"No valid data for layer {layer_idx}, skipping...")
                continue
            
            # Convert to tensors
            X = torch.stack(X).to(device)
            
            # Test the error detector based on its type
            if detector_type in ["mlp", "circular_jointly"]:
                # Binary detectors use Y
                Y = torch.stack(Y).to(device)
                accuracy, precision, recall, f1 = test_error_detector_function[detector_type](X, Y, trained_detector)
            else:
                # Separate detectors use Y_model and Y_true
                Y_model = torch.stack(Y_model).to(device)
                Y_true = torch.stack(Y_true).to(device)
                accuracy, precision, recall, f1 = test_error_detector_function[detector_type](X, Y_model, Y_true, trained_detector)
            
            print(f"Accuracy of {detector_type} error detector on layer {layer_idx}: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
            error_results[detector_type].append((layer_idx, accuracy, precision, recall, f1))
    
    return error_results

def save_results(results, error_results, output_prefix):
    """Save test results to files"""
    # Save regular probe results
    output_file = f"{output_prefix}_probe_results.json"
    with open(output_file, 'w') as f:
        serializable_results = {}
        for probe_type in results:
            serializable_results[probe_type] = {}
            for probe_target in results[probe_type]:
                serializable_results[probe_type][probe_target] = [
                    (int(layer), float(acc)) for layer, acc in results[probe_type][probe_target]
                ]
        json.dump(serializable_results, f, indent=2)
    
    # Save error detector results
    error_output_file = f"{output_prefix}_error_detector_results.json"
    with open(error_output_file, 'w') as f:
        serializable_results = {}
        for detector_type in error_results:
            serializable_results[detector_type] = [
                {
                    "layer": int(layer),
                    "accuracy": float(acc),
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1": float(f1)
                }
                for layer, acc, prec, rec, f1 in error_results[detector_type]
            ]
        json.dump(serializable_results, f, indent=2)
    
    print(f"Probe results saved to {output_file}")
    print(f"Error detector results saved to {error_output_file}")
    
    # Print summary
    print("\n===== Results Summary =====")
    
    print("\nRegular Probe Results:")
    for probe_type in results:
        print(f"\n{probe_type} probes:")
        for probe_target in results[probe_type]:
            if results[probe_type][probe_target]:
                best_layer, best_acc = max(results[probe_type][probe_target], key=lambda x: x[1])
                print(f"  {probe_target}: Best layer {best_layer}, Accuracy {best_acc:.4f}")
    
    print("\nError Detector Results:")
    for detector_type in error_results:
        if error_results[detector_type]:
            best_layer, best_acc = max([(layer, acc) for layer, acc, _, _, _ in error_results[detector_type]], key=lambda x: x[1])
            # Get other metrics for best layer
            for layer, acc, prec, rec, f1 in error_results[detector_type]:
                if layer == best_layer:
                    print(f"  {detector_type}: Best layer {best_layer}, Accuracy {best_acc:.4f}, Precision {prec:.4f}, Recall {rec:.4f}, F1 {f1:.4f}")
                    break

def main():
    """Main function to test probes on GSM8K activations"""
    if len(sys.argv) != 4:
        print("Usage: python script.py <probes_folder> <activation_path> <model_name>")
        sys.exit(1)
    
    probes_folder = sys.argv[1]
    activation_path = sys.argv[2] 
    model_name = sys.argv[3]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(42)
    
    # Load GSM8K activations
    print("Loading GSM8K activations...")
    activations, sample_info = load_gsm8k_activations(activation_path, device)
    
    # Test regular probes
    print("\n===== Testing Regular Probes =====")
    results = test_regular_probes(probes_folder, activations, sample_info, model_name, device)
    
    # Test error detectors
    print("\n===== Testing Error Detectors =====")
    error_results = test_error_detectors(probes_folder, activations, sample_info, model_name, device)
    
    # Save results
    output_prefix = f"gsm8k_test_{model_name.split('/')[-1]}"
    save_results(results, error_results, output_prefix)

if __name__ == "__main__":
    main()