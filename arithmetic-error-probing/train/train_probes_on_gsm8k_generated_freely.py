'''
python -m train.train_probes_on_gsm8k_generated_freely \
<model name> \
<path to the .pt file containing acitivations> \
<path to the sample_info.pt containing the sampling information>
<probing results>
'''

import torch
import sys
import os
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

# Global variables and constants
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = ""
activation_path = ""
sample_info_path = ""
base_folder = "gsm8k_probing_results"
target_digit_index = "start"  # Fixed target digit 
train_ratio = 0.7
seed = 42

# Global data containers
sample_to_hidden = {}
sample_info = {}
samples = []
samples_train = []
samples_test = []

def load_gsm8k_data():
    """Load GSM8K activations and sample info"""
    global sample_to_hidden, sample_info, samples, samples_train, samples_test
    
    if not os.path.exists(activation_path):
        raise FileNotFoundError(f"Activation file not found at {activation_path}")
    if not os.path.exists(sample_info_path):
        raise FileNotFoundError(f"Sample info file not found at {sample_info_path}")
    
    print(f"Loading activations from {activation_path}")
    sample_to_hidden = torch.load(activation_path, map_location=torch.device(device))
    
    print(f"Loading sample info from {sample_info_path}")
    sample_info = torch.load(sample_info_path, map_location=torch.device(device))
    
    # Get all sample keys
    all_samples = list(sample_to_hidden.keys())
    print(f"Total samples: {len(all_samples)}")
    
    # Show sample structure
    if len(all_samples) > 0:
        sample_key = all_samples[0]
        info = sample_info[sample_key]
        print(f"First sample: {sample_key}")
        print(f"Sample info: operands={info['operands']}, model_result={info['model_result']}, expected_result={info['expected_result']}, is_correct={info['is_correct']}")
    
    # Group samples by correctness and target digit for balanced sampling
    correct_samples = [k for k in all_samples if sample_info[k]['is_correct']]
    wrong_samples = [k for k in all_samples if not sample_info[k]['is_correct']]
    
    print(f"Correct samples: {len(correct_samples)}")
    print(f"Wrong samples: {len(wrong_samples)}")
    
    # Group by target digit
    correct_by_digit = {i: [] for i in range(10)}
    wrong_by_digit = {i: [] for i in range(10)}
    
    for sample_key in correct_samples:
        digit = sample_info[sample_key]['target_digit']
        correct_by_digit[digit].append(sample_key)
    
    for sample_key in wrong_samples:
        digit = sample_info[sample_key]['target_digit']
        wrong_by_digit[digit].append(sample_key)
    
    # Print distribution
    for i in range(10):
        print(f"target digit {i}: {len(correct_by_digit[i])} correct, {len(wrong_by_digit[i])} wrong")
    
    # Create balanced dataset
    samples = []
    for i in range(10):
        # Add correct samples
        if len(correct_by_digit[i]) > 0:
            samples.extend(random.sample(correct_by_digit[i], min(50, len(correct_by_digit[i]))))
        # Add wrong samples  
        if len(wrong_by_digit[i]) > 0:
            samples.extend(random.sample(wrong_by_digit[i], min(50, len(wrong_by_digit[i]))))
    
    random.shuffle(samples)
    
    # Split into train and test sets
    train_size = int(train_ratio * len(samples))
    samples_train = samples[:train_size]
    samples_test = samples[train_size:]
    
    print(f"Training samples: {len(samples_train)}")
    print(f"Test samples: {len(samples_test)}")

def prepare_data_for_layer(layer_index, value_func, samples_list):
    """Prepare input and target tensors for training or testing"""
    X = []
    Y = []
    
    for sample_key in samples_list:
        hidden_states = sample_to_hidden[sample_key]
        x = hidden_states[layer_index][0][-1]
        X.append(x)
        
        # Get the target value using sample info
        info = sample_info[sample_key]
        target_value = value_func(info)
        Y.append(torch.tensor(target_value, dtype=torch.long))  # Ensure long type for CrossEntropyLoss
    
    X = torch.stack(X).to(device)
    Y = torch.stack(Y).to(device)
    
    # Shuffle data
    perm = torch.randperm(X.shape[0])
    X = X[perm]
    Y = Y[perm]
    
    return X, Y

def prepare_error_data_for_layer(layer_index, samples_list):
    """Prepare input and target tensors for error detection probing"""
    X = []
    Y_model = []
    Y_true = []
    Y_binary = []
    
    for sample_key in samples_list:
        hidden_states = sample_to_hidden[sample_key]
        x = hidden_states[layer_index][0][-1]
        X.append(x)
        
        # Get target values from sample info
        info = sample_info[sample_key]
        
        model_digit = get_digit(info['model_result'], target_digit_index)
        true_digit = get_digit(info['expected_result'], target_digit_index)
        
        Y_model.append(torch.tensor(model_digit, dtype=torch.long))
        Y_true.append(torch.tensor(true_digit, dtype=torch.long))
        
        # Binary label: 1 if correct, 0 if wrong
        is_correct = info['is_correct']
        Y_binary.append(torch.tensor(1 if is_correct else 0, dtype=torch.long))
    
    X = torch.stack(X).to(device)
    Y_model = torch.stack(Y_model).to(device)
    Y_true = torch.stack(Y_true).to(device)
    Y_binary = torch.stack(Y_binary).to(device)
    
    # Shuffle data consistently
    perm = torch.randperm(X.shape[0])
    X = X[perm]
    Y_model = Y_model[perm]
    Y_true = Y_true[perm]
    Y_binary = Y_binary[perm]
    
    return X, Y_model, Y_true, Y_binary

def train_all_probes_and_error_detectors():
    """Train probes and error detectors for each layer"""
    
    # Get model configuration
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = getattr(config, "num_hidden_layers")
    print(f"Number of layers: {num_layers}")
    
    # Determine start layer
    sample_key = next(iter(sample_to_hidden))
    if len(sample_to_hidden[sample_key]) == num_layers + 1:
        start_layer = 1
    else:
        start_layer = 0
    
    print(f"Start layer: {start_layer}")
    
    # Define probe types and functions
    probes = ["circular", "linear", "mlp", "logistic"]
    probe_types = [
        "gt_probe",      # Ground truth result's target digit
        "output_probe",  # Model output result's target digit
    ]
    
    train_probe_function = {
        "circular": train_circular_probe,
        "linear": train_ridge_probe,
        "mlp": train_mlp_probe,
        "logistic": train_logistic_probe
    }
    
    test_probe_function = {
        "circular": test_probe_circular,
        "linear": test_probe_ridge,
        "mlp": test_probe_mlp,
        "logistic": test_probe_logistic
    }
    
    # Value functions for different probe targets
    def get_gt_digit(info):
        return get_digit(info['expected_result'], target_digit_index)
    
    def get_output_digit(info):
        return get_digit(info['model_result'], target_digit_index)
    
    value_functions = {
        "gt_probe": get_gt_digit,
        "output_probe": get_output_digit,
    }
    
    # Define error detector types and functions
    error_detector_types = ["logistic_seperately", "mlp", "mlp_seperately", "circular_seperately", "circular_jointly"]
    
    train_error_detector_function = {
        "logistic_seperately": train_logistic_error_detector_seperately,
        "mlp": train_mlp_error_detector,
        "mlp_seperately": train_mlp_error_detector_seperately,
        "circular_seperately": train_circular_error_detector_seperately,
        "circular_jointly": train_circular_error_detector_jointly
    }
    
    test_error_detector_function = {
        "logistic_seperately": test_logistic_error_detector_seperately,
        "mlp": test_mlp_error_detector,
        "mlp_seperately": test_mlp_error_detector_seperately,
        "circular_seperately": test_circular_error_detector_seperately,
        "circular_jointly": test_circular_error_detector_jointly
    }
    
    # Initialize accuracy dictionaries
    accuracy_and_models = {}
    for probe in probes:
        accuracy_and_models[probe] = {probe_type: [] for probe_type in probe_types}
    
    # Initialize error detector accuracy dictionary
    error_detector_accuracy = {}
    for detector_type in error_detector_types:
        error_detector_accuracy[detector_type] = []
    
    # Train probes for each type and layer
    for probe in probes:
        print(f"\n=== Training {probe} probes ===")
        
        for probe_type in probe_types:
            print(f"\n--- Training {probe} on {probe_type} ---")
            
            for layer_index in tqdm(range(start_layer, len(sample_to_hidden[sample_key]))):
                # Set seed for reproducibility
                seed_everything(seed)
                
                # Get value function
                value_func = value_functions[probe_type]
                
                # Prepare data for this layer
                X_train, Y_train = prepare_data_for_layer(layer_index, value_func, samples_train)
                X_test, Y_test = prepare_data_for_layer(layer_index, value_func, samples_test)
                
                # Train the probe
                trained_probe = train_probe_function[probe](X_train, Y_train)
                
                # Test the probe
                accuracy = test_probe_function[probe](X_test, Y_test, trained_probe)
                
                print(f"Accuracy of {probe} probe on {probe_type} on layer {layer_index} is {accuracy:.4f}")
                accuracy_and_models[probe][probe_type].append((accuracy, trained_probe))
    
    # Train error detectors for each type and layer
    print(f"\n=== Training error detectors ===")
    
    for detector_type in error_detector_types:
        print(f"\n--- Training {detector_type} error detector ---")
        
        for layer_index in tqdm(range(start_layer, len(sample_to_hidden[sample_key]))):
            # Set seed for reproducibility
            seed_everything(seed)
            
            # Prepare data for error detection
            X_train, Y_model_train, Y_true_train, Y_binary_train = prepare_error_data_for_layer(layer_index, samples_train)
            X_test, Y_model_test, Y_true_test, Y_binary_test = prepare_error_data_for_layer(layer_index, samples_test)
            
            # Train the detector based on its type
            if detector_type in ["mlp", "circular_jointly"]:
                # Binary detectors use Y_binary
                trained_detector = train_error_detector_function[detector_type](X_train, Y_binary_train)
                accuracy, precision, recall, f1 = test_error_detector_function[detector_type](X_test, Y_binary_test, trained_detector)
            else:
                # Separate detectors use Y_model and Y_true
                trained_detector = train_error_detector_function[detector_type](X_train, Y_model_train, Y_true_train)
                accuracy, precision, recall, f1 = test_error_detector_function[detector_type](X_test, Y_model_test, Y_true_test, trained_detector)
            
            print(f"Accuracy of {detector_type} error detector on layer {layer_index}: Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
            error_detector_accuracy[detector_type].append((accuracy, precision, recall, f1, trained_detector))
    
    return accuracy_and_models, error_detector_accuracy

def save_results(results, error_results):
    """Save the training results and test samples to files"""
    # Create base directory
    os.makedirs(base_folder, exist_ok=True)
    
    # Save test samples
    test_samples_path = f"{base_folder}/test_samples_digit{target_digit_index}"
    torch.save(samples_test, test_samples_path)
    print(f"Saved test samples to {test_samples_path}")
    
    # Print and save results for each probe type
    for probe_type, type_results in results.items():
        print(f"\n{probe_type.capitalize()} probe results:")
        
        # Create directory for this probe type
        probe_dir = f"{base_folder}/{probe_type}"
        os.makedirs(probe_dir, exist_ok=True)
        
        for name, probes in type_results.items():
            if not probes:
                continue
                
            # Find best performing probe and its layer
            best_idx, (best_acc, _) = max(enumerate(probes), key=lambda x: x[1][0])
            print(f"  {name}: Layer {best_idx}, Accuracy {best_acc:.4f}")
            
            # Save results
            torch.save(probes, f"{probe_dir}/{name}_digit{target_digit_index}")
    
    # Create directory for error detectors
    error_dir = f"{base_folder}/error_detectors"
    os.makedirs(error_dir, exist_ok=True)
    
    # Print and save results for each error detector type
    print(f"\nError detector results:")
    for detector_type, detectors in error_results.items():
        if not detectors:
            continue
            
        # Find best performing detector and its layer
        best_idx, (best_acc, best_prec, best_rec, best_f1, _) = max(enumerate(detectors), key=lambda x: x[1][0])
        print(f"  {detector_type}: Layer {best_idx}, Accuracy {best_acc:.4f}, Precision: {best_prec:.4f}, Recall: {best_rec:.4f}, F1-score: {best_f1:.4f}")
        
        # Save results
        torch.save(detectors, f"{error_dir}/{detector_type}_digit{target_digit_index}")

def main():
    """Main function to run the probe training pipeline"""
    global model_name, activation_path, sample_info_path, base_folder
    
    # Parse command line arguments
    if len(sys.argv) < 4:
        print("Usage: python script.py <model_name> <activation_path> <sample_info_path> [base_folder]")
        sys.exit(1)
    
    model_name = sys.argv[1]
    activation_path = sys.argv[2]
    sample_info_path = sys.argv[3]
    
    if len(sys.argv) > 4:
        base_folder = sys.argv[4]
    else:
        base_folder = f"gsm8k_probing_results_{model_name.split('/')[-1]}"
    
    random.seed(42)
    
    # Load GSM8K data
    load_gsm8k_data()
    
    # Save train/test split
    os.makedirs(base_folder, exist_ok=True)
    torch.save(samples_train, f"{base_folder}/training_samples")
    torch.save(samples_test, f"{base_folder}/testing_samples")
    
    # Train all probes and error detectors
    results, error_results = train_all_probes_and_error_detectors()
    
    # Save results
    save_results(results, error_results)

if __name__ == "__main__":
    main()