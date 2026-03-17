
'''
python -m train.train_probes_on_gsm8k <model name> <path to the folder containing activations>
'''

import torch
import re
import sys
import os
from model import RidgeRegression, MultiClassLogisticRegression, MLP, CircularProbe, RidgeRegressionErrorDetector, LinearBinaryClassifier, CircularErrorDetector
from tqdm import tqdm
import json
import random
from utils import get_digit
from tqdm import tqdm
import model as model
from model import (
    train_circular_probe, test_probe_circular,
    
    train_ridge_probe, train_ridge_probe_closed_form, test_probe_ridge,
    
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
sys.modules['model'] = model


device = "cuda"
#model_name = "google/gemma-2-2b-it"
model_name = sys.argv[1]
#mode = "_wrong_data_only"
#mode = "_all"
mode = "all"
if len(mode) != 0:
    mode = "_"+mode


#get all activation
activations = {}
activation_folder = sys.argv[2]
for variant_index in range(0,560):
    variant_activation = torch.load(f"{activation_folder}/activation_{variant_index}",map_location = torch.device(device))
    for i in variant_activation:
        activations[i] = variant_activation[i]

#get all model response
response_data = {}
response_folder = "gsm8k_data/model_response"
left_equations = {}
model_answers = {}
for dataset_index in range(0,560,10):
    results_file = f"{response_folder}/{model_name.split('/')[-1]}_evaluation_results_gen{mode}_{dataset_index}.json"
    with open(results_file, 'r') as f:
        results = json.load(f)
    for variant_index in results:
        data = results[str(variant_index)]["results"]
        for data_index in range(len(data)):
            response_data[(int(variant_index), data_index)] = data[data_index]
            
            selected_equation = data[data_index].get("selected_equation", "")
            if selected_equation and '=' in selected_equation:
                parts = selected_equation.split('=', 1)
                left = parts[0].strip()
                right = parts[1].strip() if len(parts) > 1 else ""
                left_equations[(int(variant_index), data_index)] = left
                model_answers[(int(variant_index), data_index)] = right
            else:
                left_equations[(int(variant_index), data_index)] = ""
                model_answers[(int(variant_index), data_index)] = ""

#prepare the data
num_layers = len(list(activations.values())[0]) #to
start_layer = 1

#Enhanced probe types and functions
#probes = ["circular", "linear", "mlp", "logistic"]
probes = ["linear"]
probe_types = ["gt_probe", "output_probe"]

train_probe_function = {
    "circular": train_circular_probe,
    "linear": train_ridge_probe_closed_form,
    "mlp": train_mlp_probe,
    "logistic": train_logistic_probe
}

test_probe_function = {
    "circular": test_probe_circular,
    "linear": test_probe_ridge,
    "mlp": test_probe_mlp,
    "logistic": test_probe_logistic
}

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

target_digit_index = 3
index_starting_by_digit_correct = {}
index_starting_by_digit_wrong = {}

for i in range(10):
    index_starting_by_digit_correct[i] = []
    index_starting_by_digit_wrong[i] = []
for i in left_equations:
    left, right = left_equations[i], model_answers[i]
    try:
        if left:  
            int_right = int(right)
            left_value = eval(left.strip(), {"__builtins__": None}, {})
            if left_value < 1000 and left_value == int_right: 
                index_starting_by_digit_correct[get_digit(left_value, target_digit_index)].append(i)
            if left_value < 1000 and left_value != int_right: 
                index_starting_by_digit_wrong[get_digit(left_value, target_digit_index)].append(i)
    except:
        pass

# Prepare samples
random.seed(42)
samples = []
for i in range(0,10):  # Include all digits 0-9
    if len(index_starting_by_digit_correct[i]) > 0:
        samples += random.sample(index_starting_by_digit_correct[i], min(50, len(index_starting_by_digit_correct[i])))
    if len(index_starting_by_digit_wrong[i]) > 0:
        samples += random.sample(index_starting_by_digit_wrong[i], min(50, len(index_starting_by_digit_wrong[i])))

# Global train/test split for probes
random.seed(42)
random.shuffle(samples)
split_idx = int(0.8 * len(samples))
train_indices = samples[:split_idx]
test_indices = samples[split_idx:]

print(f"Total samples: {len(samples)}")
print(f"Train samples: {len(train_indices)}")
print(f"Test samples: {len(test_indices)}")

# Global train/test split for error detectors (separate split)
random.seed(42)  
error_detector_samples = samples.copy()
random.shuffle(error_detector_samples)
error_split_idx = int(0.8 * len(error_detector_samples))
error_train_indices = error_detector_samples[:error_split_idx]
error_test_indices = error_detector_samples[error_split_idx:]

print(f"Error detector train samples: {len(error_train_indices)}")
print(f"Error detector test samples: {len(error_test_indices)}")

# Initialize accuracy dictionaries for all probe types
accuracy_and_models = {}
for probe in probes:
    accuracy_and_models[probe] = {
        "gt_probe": [],
        "output_probe": []
    }

# Train all probe types
for probe in probes:
    print(f"\n=== Training {probe} probes ===")
    
    for probe_type in probe_types:
        print(f"\n--- Training {probe} on {probe_type} ---")
        
        # Calculate majority baseline for this probe type
        test_labels = []
        for j in test_indices:
            if probe_type == "gt_probe":
                test_labels.append(get_digit(eval(left_equations[j].strip(), {"__builtins__": None}, {}), target_digit_index))
            elif probe_type == "output_probe":
                test_labels.append(get_digit(int(model_answers[j]), target_digit_index))
        
        test_label_counts = {}
        for label in test_labels:
            test_label_counts[label] = test_label_counts.get(label, 0) + 1
        
        majority_label = max(test_label_counts, key=test_label_counts.get)
        majority_ratio = test_label_counts[majority_label] / len(test_labels)
        
        print(f"Test data distribution for {probe_type}:")
        for digit in sorted(test_label_counts.keys()):
            print(f"  Digit {digit}: {test_label_counts[digit]} samples")
        print(f"Majority baseline: {majority_ratio:.4f} (digit {majority_label})")
        
        for layer_index in tqdm(range(start_layer, num_layers)):
            # Prepare training data
            X_train = []
            Y_train = []
            for j in train_indices:
                X_train.append(activations[j][layer_index][0][-1])
                if probe_type == "gt_probe":
                    Y_train.append(torch.tensor(get_digit(eval(left_equations[j].strip(), {"__builtins__": None}, {}), target_digit_index)))
                elif probe_type == "output_probe":
                    Y_train.append(torch.tensor(get_digit(int(model_answers[j]), target_digit_index)))

            # Prepare test data
            X_test = []
            Y_test = []
            for j in test_indices:
                X_test.append(activations[j][layer_index][0][-1])
                if probe_type == "gt_probe":
                    Y_test.append(torch.tensor(get_digit(eval(left_equations[j].strip(), {"__builtins__": None}, {}), target_digit_index)))
                elif probe_type == "output_probe":
                    Y_test.append(torch.tensor(get_digit(int(model_answers[j]), target_digit_index)))

            if len(X_train) == 0 or len(Y_train) == 0:
                print(f"  Layer {layer_index}: No valid training samples.")
                continue
            
            X_train, X_test = torch.stack(X_train), torch.stack(X_test)
            Y_train, Y_test = torch.stack(Y_train), torch.stack(Y_test)
            
            # Train the probe
            trained_probe = train_probe_function[probe](X_train, Y_train)
            
            # Test the probe
            accuracy = test_probe_function[probe](X_test, Y_test, trained_probe)
            print(f"Accuracy of {probe} probe on {probe_type} on layer {layer_index} is {accuracy}.")
            accuracy_and_models[probe][probe_type].append((accuracy, trained_probe, majority_ratio))

# Initialize accuracy dictionaries for all error detector types
error_detector_types = ["logistic_seperately", "mlp", "mlp_seperately", "circular_seperately", "circular_jointly"]
error_detector_types = []
error_detector_accuracy = {}
for detector_type in error_detector_types:
    error_detector_accuracy[detector_type] = []

# Calculate majority baseline for error detectors
error_test_binary_labels = []
for j in error_test_indices:
    try:
        model_digit = get_digit(int(model_answers[j]), target_digit_index)
        true_digit = get_digit(eval(left_equations[j].strip(), {"__builtins__": None}, {}), target_digit_index)
        error_test_binary_labels.append(1 if model_digit == true_digit else 0)
    except:
        pass

error_label_counts = {0: 0, 1: 0}
for label in error_test_binary_labels:
    error_label_counts[label] += 1

error_majority_ratio = max(error_label_counts.values()) / len(error_test_binary_labels)
print(f"\nError detector test data distribution:")
print(f"  Correct (1): {error_label_counts[1]} samples")
print(f"  Wrong (0): {error_label_counts[0]} samples") 
print(f"Majority baseline: {error_majority_ratio:.4f}")

# Train all error detector types
for detector_type in error_detector_types:
    print(f"\n=== Training {detector_type} error detector ===")
    
    for layer_index in tqdm(range(start_layer, num_layers)):
        # Prepare training data
        X_train = []
        Y_train = []
        Y_model_train = []
        Y_true_train = []
        
        for j in error_train_indices:
            try:
                model_digit = get_digit(int(model_answers[j]), target_digit_index)
                true_digit = get_digit(eval(left_equations[j].strip(), {"__builtins__": None}, {}), target_digit_index)
                
                X_train.append(activations[j][layer_index][0][-1])  
                if detector_type in ["mlp", "circular_jointly"]:
                    Y_train.append(torch.tensor(1 if model_digit == true_digit else 0))
                else:
                    Y_model_train.append(torch.tensor(model_digit))
                    Y_true_train.append(torch.tensor(true_digit))
            except:
                pass

        # Prepare test data (using original test set)
        X_test = []
        Y_test = []
        Y_model_test = []
        Y_true_test = []
        
        for j in error_test_indices:
            try:
                model_digit = get_digit(int(model_answers[j]), target_digit_index)
                true_digit = get_digit(eval(left_equations[j].strip(), {"__builtins__": None}, {}), target_digit_index)
                
                X_test.append(activations[j][layer_index][0][-1])
                
                if detector_type in ["mlp", "circular_jointly"]:
                    Y_test.append(torch.tensor(1 if model_digit == true_digit else 0))
                else:
                    Y_model_test.append(torch.tensor(model_digit))
                    Y_true_test.append(torch.tensor(true_digit))
            except:
                pass

        # Skip if no valid samples
        if detector_type in ["mlp", "circular_jointly"]:
            if len(X_train) == 0 or len(Y_train) == 0:
                print(f"  Layer {layer_index}: No valid samples.")
                continue
                
            X_train, X_test = torch.stack(X_train), torch.stack(X_test)
            Y_train, Y_test = torch.stack(Y_train), torch.stack(Y_test)
            
            # Train the detector
            trained_detector = train_error_detector_function[detector_type](X_train, Y_train)
            
            # Test the detector
            accuracy, precision, recall, f1 = test_error_detector_function[detector_type](X_test, Y_test, trained_detector)
            print(f"Accuracy of {detector_type} error detector on layer {layer_index} is {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
            error_detector_accuracy[detector_type].append((accuracy, precision, recall, f1, trained_detector, error_majority_ratio))

        else:  # For separate detectors
            if len(X_train) == 0 or len(Y_model_train) == 0 or len(Y_true_train) == 0:
                print(f"  Layer {layer_index}: No valid samples.")
                continue
                
            X_train, X_test = torch.stack(X_train), torch.stack(X_test)
            Y_model_train, Y_model_test = torch.stack(Y_model_train), torch.stack(Y_model_test)
            Y_true_train, Y_true_test = torch.stack(Y_true_train), torch.stack(Y_true_test)
            
            # Train the detector
            trained_detector = train_error_detector_function[detector_type](X_train, Y_model_train, Y_true_train)
            
            # Test the detector
            accuracy, precision, recall, f1 = test_error_detector_function[detector_type](X_test, Y_model_test, Y_true_test, trained_detector)
            print(f"Accuracy of {detector_type} error detector on layer {layer_index} is {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
            error_detector_accuracy[detector_type].append((accuracy, precision, recall, f1, trained_detector, error_majority_ratio))

# Create folder if it doesn't exist
folder = f"gsm8k/{model_name.split('/')[-1]}_trained_detectors"
os.makedirs(folder, exist_ok=True)

torch.save(samples, f"{folder}/samples")
torch.save(train_indices, f"{folder}/probe_train_indices")
torch.save(test_indices, f"{folder}/probe_test_indices")
torch.save(error_train_indices, f"{folder}/error_train_indices")
torch.save(error_test_indices, f"{folder}/error_test_indices")

# Save all trained probes
for probe in probes:
    os.makedirs(f"{folder}/{probe}", exist_ok=True)
    for target_type in accuracy_and_models[probe]:
        torch.save(accuracy_and_models[probe][target_type], f"{folder}/{probe}/{target_type}_probe_digit{target_digit_index}")
        print(f"Saved {probe} probe for {target_type} to {folder}/{probe}/{target_type}_probe_digit{target_digit_index}")

# Save all trained error detectors
for detector_type in error_detector_types:
    os.makedirs(f"{folder}/error_detectors", exist_ok=True)
    torch.save(error_detector_accuracy[detector_type], f"{folder}/error_detectors/{detector_type}_digit{target_digit_index}")
    print(f"Saved {detector_type} error detector to {folder}/error_detectors/{detector_type}_digit{target_digit_index}")

# Print summary of best performing error detectors for each type
print("\n=== Error Detector Performance Summary ===")
for detector_type in error_detector_types:
    if error_detector_accuracy[detector_type]:
        best_entry = max(error_detector_accuracy[detector_type], key=lambda x: x[0])  # Sort by accuracy
        best_layer = error_detector_accuracy[detector_type].index(best_entry) + start_layer
        print(f"Best {detector_type} error detector: Layer {best_layer}")
        print(f"  Accuracy: {best_entry[0]:.4f}, Precision: {best_entry[1]:.4f}, Recall: {best_entry[2]:.4f}, F1-score: {best_entry[3]:.4f}")
    else:
        print(f"No valid {detector_type} error detector trained")