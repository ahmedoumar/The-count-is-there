import torch
import json
import os
import re
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support
from utils import seed_everything
from counting_vlm_backend import normalize_model_tag
from model import (
    RidgeRegression, train_ridge_probe, test_probe_ridge, 
    train_mlp_probe, test_probe_mlp, 
    train_logistic_probe, test_probe_logistic, 
    train_circular_probe, test_probe_circular, 
    train_mlp_error_detector, test_mlp_error_detector, 
    train_circular_error_detector_seperately, test_circular_error_detector_seperately, 
    train_logistic_error_detector_seperately, test_logistic_error_detector_seperately, 
    train_circular_error_detector_jointly, test_circular_error_detector_jointly
)
from copy import deepcopy


def unique_in_order(values):
    seen = set()
    out = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out

WORD_TO_INT = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
}

def parse_response(response):
    # Handle non-string inputs
    if not isinstance(response, str):
        return 0  # Fallback

    # Step 1: preferred format {N}
    match = re.search(r'\{(\d+)\}', response)
    if match:
        return int(match.group(1))

    # Step 2: any digit sequence (take last occurrence)
    numbers = re.findall(r'\d+', response)
    if numbers:
        return int(numbers[-1])

    # Step 3: spelled-out number word (e.g. "four objects")
    lower = response.lower()
    for word, val in WORD_TO_INT.items():
        if re.search(rf'\b{word}\b', lower):
            return val

    return 0

def prepare_data_for_layer(id_to_hidden, layer_idx, metadata, value_func, device="cuda"):
    """
    Prepare input X and target Y for a specific layer.
    value_func: function that takes a metadata item and returns the target value (int).
    """
    X = []
    Y = []
    
    for item in metadata:
        sample_id = item['id']
        if sample_id in id_to_hidden:
            hidden_states = id_to_hidden[sample_id]
            # Get specific layer
            layer_data = hidden_states[layer_idx].squeeze()
            if isinstance(layer_data, torch.Tensor):
                layer_data = layer_data.float().numpy()
            
            target_val = value_func(item)
            
            X.append(layer_data)
            Y.append(target_val)
            
    X = torch.tensor(np.array(X), dtype=torch.float32).to(device)
    Y = torch.tensor(np.array(Y), dtype=torch.float32).to(device)
    
    return X, Y

def prepare_error_data_for_layer(id_to_hidden, layer_idx, metadata, device="cuda"):
    """
    Prepare data for error detectors.
    Returns X, Y_model (predicted count), Y_true (true count), Y_binary (1=correct, 0=wrong)
    """
    X = []
    Y_model = []
    Y_true = []
    Y_binary = []
    
    for item in metadata:
        sample_id = item['id']
        if sample_id in id_to_hidden:
            hidden_states = id_to_hidden[sample_id]
            # Get specific layer
            layer_data = hidden_states[layer_idx].squeeze()
            if isinstance(layer_data, torch.Tensor):
                layer_data = layer_data.float().numpy()
            
            true_count = item['count']
            model_pred = parse_response(item.get('model_response', ''))
            is_correct = 1 if model_pred == true_count else 0
            
            X.append(layer_data)
            # Clamp model prediction to be within [1, 9] for 1-9 class classification
            clamped_pred = clamp(model_pred, 1, 9)
            Y_model.append(clamped_pred)
            Y_true.append(true_count)
            Y_binary.append(is_correct)
            
    X = torch.tensor(np.array(X), dtype=torch.float32).to(device)
    Y_model = torch.tensor(np.array(Y_model), dtype=torch.float32).to(device)
    Y_true = torch.tensor(np.array(Y_true), dtype=torch.float32).to(device)
    Y_binary = torch.tensor(np.array(Y_binary), dtype=torch.float32).to(device)
    
    return X, Y_model, Y_true, Y_binary

def clamp(n, minn, maxn):
    return max(min(n, maxn), minn)

def clone_probe_to_cpu(probe):
    """Deep-copy a probe and place the copy on CPU to reduce GPU memory pressure."""
    if isinstance(probe, tuple):
        return tuple(deepcopy(p).cpu() for p in probe)
    if isinstance(probe, list):
        return [deepcopy(p).cpu() for p in probe]
    return deepcopy(probe).cpu()

def move_probe_to_device(probe, device):
    """Move a probe (or tuple/list of probes) to target device."""
    if isinstance(probe, tuple):
        return tuple(p.to(device) for p in probe)
    if isinstance(probe, list):
        return [p.to(device) for p in probe]
    return probe.to(device)


def get_probe_predictions(probe, X, arch):
    """Extract predictions from a probe for computing classification metrics."""
    probe.eval()
    with torch.no_grad():
        if arch == "linear":
            y_pred = probe(X).long()
        elif arch == "mlp":
            _, y_pred_idx = torch.max(probe(X), 1)
            # MLP/logistic use 0-indexed classes, map back to 1-9
            y_pred = y_pred_idx + 1
        elif arch == "logistic":
            outputs = probe(X)
            _, y_pred_idx = torch.max(outputs, 1)
            y_pred = y_pred_idx + 1
        elif arch == "circular":
            y_pred = torch.round(probe.forward_digit(X)) % 10
        else:
            return None
    return y_pred.cpu().numpy()

def evaluate_detector_detailed(model, id_to_hidden, layer_idx, metadata, detector_type, device="cuda"):
    """
    Generate detailed per-sample results for the best detector.
    """
    print(f"Generating detailed results for {detector_type} at layer {layer_idx}...")
    X, Y_model, Y_true, Y_binary = prepare_error_data_for_layer(id_to_hidden, layer_idx, metadata, device)
    model = move_probe_to_device(model, device)
    
    # Ensure model is in eval mode
    if isinstance(model, (list, tuple)):
        for m in model: m.eval()
    else:
        model.eval()
        
    results = []
    
    with torch.no_grad():
        if detector_type == "mlp":
            outputs = model(X)
            # probs = torch.nn.functional.softmax(outputs, dim=1)
            # _, preds = torch.max(outputs, 1)
            
            # # Entropy-based confidence
            # log_probs = torch.log(probs + 1e-10)
            # entropy = -torch.sum(probs * log_probs, dim=1)
            # max_entropy = torch.log(torch.tensor(outputs.size(1), dtype=torch.float, device=device))
            # confidence = 1.0 - (entropy / max_entropy)
            
            # # Predictions are 0 (wrong) or 1 (correct)
            # predictions = preds.cpu().numpy()
            # confidences = confidence.cpu().numpy()
            probs = torch.sigmoid(outputs).view(-1)
            preds = (probs > 0.5).long()
            
            # Distance-from-threshold confidence
            confidence = (2 * torch.abs(probs - 0.5)).clamp(0, 1)
            
            predictions = preds.cpu().numpy()
            confidences = confidence.cpu().numpy()
        elif detector_type == "circular_jointly":
            predicted_result = model(X)
            predicted_probs = torch.sigmoid(predicted_result)
            predicted_labels = (predicted_probs > 0.5).int()
            
            # Distance-from-threshold confidence
            conf = 2 * torch.abs(predicted_probs - 0.5)
            
            predictions = predicted_labels.cpu().numpy().flatten()
            confidences = conf.cpu().numpy().flatten()
            
        elif detector_type == "logistic_seperately" or detector_type == "mlp_seperately":
            probe_1, probe_2 = model
            outputs_1 = probe_1(X)
            outputs_2 = probe_2(X)
            
            probs_1 = torch.nn.functional.softmax(outputs_1, dim=1)
            probs_2 = torch.nn.functional.softmax(outputs_2, dim=1)
            
            max_probs_1, pred_model = torch.max(probs_1, dim=1)
            max_probs_2, pred_true = torch.max(probs_2, dim=1)
            
            combined_conf = torch.sqrt(max_probs_1 * max_probs_2)
            
            # Prediction: 1 if model matches true, 0 otherwise
            # But wait, self_correction checks 'predicted_error'. 
            # If pred_model == pred_true, it thinks the model is CORRECT (0 error).
            # If pred_model != pred_true, it thinks the model is WRONG (1 error).
            # The standard 'prediction' key in test_2_shots is usually 0 for error, 1 for correct? 
            # Let's check test_2_shots again. 
            # It returns 'prediction': y_pred[i].item() which is 0 or 1.
            # In prepare_error_data: is_correct = 1 if model_pred == true_count else 0.
            # So 1 means Correct, 0 means Error.
            
            is_match = (pred_model == pred_true).int()
            predictions = is_match.cpu().numpy()
            confidences = combined_conf.cpu().numpy()
            
        elif detector_type == "circular_seperately":
            probe_1, probe_2 = model
            # Circular probes return angle/digit directly via forward_digit?
            # Creating equivalent of forward_digit here or calling it if available.
            # model.py CircularProbe has forward_digit.
            
            pred_model = torch.round(probe_1.forward_digit(X)) % 10
            pred_true = torch.round(probe_2.forward_digit(X)) % 10
            
            # Confidence approximation using vector length if accessible, 
            # but model.py CircularProbe.forward returns projected [batch, 2].
            proj_1 = probe_1(X)
            proj_2 = probe_2(X)
            clarity_1 = torch.sqrt(torch.sum(proj_1**2, dim=1))
            clarity_2 = torch.sqrt(torch.sum(proj_2**2, dim=1))
            
            combined_conf = (clarity_1 + clarity_2) / 2
            # Normalize simplisticly
            norm_conf = torch.tanh(combined_conf / 5.0)
            
            is_match = (pred_model == pred_true).int()
            predictions = is_match.cpu().numpy()
            confidences = norm_conf.cpu().numpy()

    # Build detailed result list
    # Metadata is iterated in same order as X was built
    for i, item in enumerate(metadata):
        # Determine predicted_error: if prediction is 1 (Correct), error is 0. If 0 (Wrong), error is 1.
        # Self-correction expects 'predicted_error': 1 means it thinks there is an error.
        
        pred_val = predictions[i]
        predicted_error = 1 if pred_val == 0 else 0
        
        # Ground truth
        true_val = Y_binary[i].item() # 1 if correct, 0 if wrong
        true_error = 1 if true_val == 0 else 0
        
        results.append({
            "id": item['id'],
            "question": item.get('question'),
            "prediction": int(pred_val),    # 1=Correct, 0=Error
            "ground_truth": int(true_val),  # 1=Correct, 0=Error
            "confidence": float(confidences[i]),
            "predicted_error": predicted_error,
            "true_error": true_error,
            "model_response": item.get('model_response', ''),
            "true_count": item['count']
        })
        
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe_type", type=int, default=-1, help="Specific legacy probe type index (optional, -1 runs standard suite)")
    parser.add_argument("--model_name", type=str, default="Qwen2-VL-3B-Instruct", help="Model name used for generating activations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data_dir", type=str, default="data/counting", help="Directory containing metadata")
    parser.add_argument("--activation_dir", type=str, default="generate_response_and_activation", help="Directory containing activations")
    parser.add_argument("--output_dir", type=str, default="probing_results", help="Directory to save trained probes and reports")
    parser.add_argument("--test_size", type=float, default=0.2, help="Fraction of data for test set (default: 0.2). Use 0.5 for CountBench.")
    parser.add_argument("--patch_aggregation", type=str, default=None,
                        help="Patch aggregation suffix used when saving activations (e.g. 'mean' or 'last'). "
                             "If provided, the activation filename is expected to contain this suffix.")
    args = parser.parse_args()

    # Set Global Seed
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Configuration & Naming
    data_name = os.path.basename(os.path.normpath(args.data_dir))
    model_name_candidates = unique_in_order(
        [args.model_name, normalize_model_tag(args.model_name)]
    )
    checked_activation_paths = []
    activation_path = None
    model_tag = None
    # Build filename suffixes to try: with explicit aggregation tag first, then bare fallback
    agg_suffixes = []
    if args.patch_aggregation:
        agg_suffixes.append(f"_{args.patch_aggregation}")
    agg_suffixes.append("")  # bare name for backward compatibility
    for candidate in model_name_candidates:
        for agg_suffix in agg_suffixes:
            candidate_path = os.path.join(
                args.activation_dir, f"{candidate}_{data_name}{agg_suffix}_hidden_states.pt"
            )
            checked_activation_paths.append(candidate_path)
            if os.path.exists(candidate_path):
                activation_path = candidate_path
                model_tag = candidate
                break
        if activation_path is not None:
            break
    
    # Base output folder
    base_folder = args.output_dir
    os.makedirs(base_folder, exist_ok=True)

    # Save run config for reproducibility
    config_path = os.path.join(base_folder, f"run_config_{data_name}_{args.model_name}.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Saved run config to {config_path}")
    
    if activation_path is None:
        print("Activation file not found. Checked paths:")
        for path in checked_activation_paths:
            print(f"  - {path}")
        return
    
    print(f"Using model tag '{model_tag}' for file resolution.")
    print(f"Loading activations from {activation_path}...")
    id_to_hidden = torch.load(activation_path, weights_only=False)
    
    # Try to load metadata with responses
    metadata_path = None
    checked_response_paths = []
    for candidate in unique_in_order([model_tag] + model_name_candidates):
        for agg_suffix in agg_suffixes:
            candidate_path = os.path.join(
                args.activation_dir, f"{candidate}_{data_name}{agg_suffix}_responses.json"
            )
            checked_response_paths.append(candidate_path)
            if os.path.exists(candidate_path):
                metadata_path = candidate_path
                break
        if metadata_path is not None:
            break
    
    if metadata_path is not None:
        print(f"Loading metadata WITH RESPONSES from {metadata_path}...")
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        print("Warning: Response file not found. Checked paths:")
        for path in checked_response_paths:
            print(f"  - {path}")
        print("Loading original metadata.")
        metadata_path = os.path.join(args.data_dir, "metadata.jsonl")
        with open(metadata_path, 'r') as f:
            metadata = [json.loads(line) for line in f]

    # Filter metadata to those with activations
    valid_metadata = [item for item in metadata if item['id'] in id_to_hidden]
    if not valid_metadata:
        print("[ERROR] No metadata items matched available activations. Aborting.")
        return
    
    # Balancing Logic
    print("Balancing dataset...")
    meta_by_count = {}
    for item in valid_metadata:
        count = item['count']
        if count not in meta_by_count:
            meta_by_count[count] = []
        meta_by_count[count].append(item)
        
    balanced_metadata = []
    # Filter out very sparse counts
    valid_counts = [c for c, items in meta_by_count.items() if len(items) >= 10]
    
    if not valid_counts:
        print("Warning: Data too sparse to balance. Using full dataset.")
        balanced_metadata = valid_metadata
    else:
        min_samples = min(len(meta_by_count[c]) for c in valid_counts)
        print(f"Balancing: Keeping {min_samples} samples per count class {valid_counts}")
        rng = np.random.RandomState(args.seed)
        for c in valid_counts:
            selected = rng.choice(meta_by_count[c], min_samples, replace=False)
            balanced_metadata.extend(selected)

    if len(balanced_metadata) < 2:
        print("[ERROR] Not enough balanced samples to create train/test split.")
        return
            
    # Split Train/Test (Metadata first), stratified by count when feasible.
    stratify_labels = [item['count'] for item in balanced_metadata]
    try:
        train_meta, test_meta = train_test_split(
            balanced_metadata,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=stratify_labels,
        )
    except ValueError as e:
        print(f"[WARN] Stratified split failed ({e}). Falling back to non-stratified split.")
        train_meta, test_meta = train_test_split(balanced_metadata, test_size=args.test_size, random_state=args.seed)
    
    print(f"Train size: {len(train_meta)}, Test size: {len(test_meta)}")
    # Save Metadata splits for reproducibility/analysis
    with open(os.path.join(base_folder, f"training_samples_{data_name}_{model_tag}.json"), "w") as f:
        json.dump(train_meta, f, indent=2)
    with open(os.path.join(base_folder, f"testing_samples_{data_name}_{model_tag}.json"), "w") as f:
        json.dump(test_meta, f, indent=2)
    print(f"Saved training/testing metadata (JSON) to {base_folder}")
    
    # Get num layers
    first_id = train_meta[0]['id']
    num_layers = len(id_to_hidden[first_id])
    print(f"Detected {num_layers} layers.")

    # Define Probes and Tasks
    # Supported: Linear (Ridge), MLP, Circular, Logistic
    architectures = ["linear", "mlp", "circular", "logistic"]
    all_error_detectors = ["mlp", "circular_jointly", "logistic_seperately", "circular_seperately"]
    
    # Tasks: GT Probe, Output Probe
    tasks = {
        "gt_probe": lambda item: item['count'],
        "output_probe": lambda item: clamp(parse_response(item.get('model_response', '')), 1, 9)
    }
    
    probe_queue = architectures
    error_detectors_to_run = all_error_detectors
    
    # Legacy Probe Type Support / Filtering
    # 0=Ridge, 1=MLP, 2=Logistic, 3=Circular, 4=Error Detector (MLP), 5=Error Detector (Circular), 6=Error Detector (Logistic), 7=Error Detector (Circular Jointly)
    if args.probe_type != -1:
        if args.probe_type == 0:
            probe_queue = ["linear"]
            error_detectors_to_run = []
        elif args.probe_type == 1:
            probe_queue = ["mlp"]
            error_detectors_to_run = []
        elif args.probe_type == 2:
            probe_queue = ["logistic"]
            error_detectors_to_run = []
        elif args.probe_type == 3:
            probe_queue = ["circular"]
            error_detectors_to_run = []
        elif args.probe_type == 4:
            probe_queue = []
            error_detectors_to_run = ["mlp"]
        elif args.probe_type == 5:
            probe_queue = []
            error_detectors_to_run = ["circular_seperately"]
        elif args.probe_type == 6:
            probe_queue = []
            error_detectors_to_run = ["logistic_seperately"]
        elif args.probe_type == 7:
            probe_queue = []
            error_detectors_to_run = ["circular_jointly"]
            
        print(f"Selected Configuration (Type {args.probe_type}): Probes={probe_queue}, Detectors={error_detectors_to_run}")

    # 1. Train Standard Probes (GT & Output)
    # Output structure: probing_results/{probe_architecture}/{task}_digitX (no digitX here, just task)
    
    # Global tracking
    # Global tracking separated by task
    # "gt_probe", "output_probe", "error_detection"
    results_by_task = {
        "gt_probe": {"meta": [], "best": {'score': -1.0, 'model': None, 'filename': None, 'architecture': None}},
        "output_probe": {"meta": [], "best": {'score': -1.0, 'model': None, 'filename': None, 'architecture': None}},
        "error_detection": {"meta": [], "best_per_type": {}}
    }
    
    accuracy_results = {}
    
    for arch in probe_queue:
        accuracy_results[arch] = {}
        for task_name, value_func in tasks.items():
            print(f"\n=== Training {arch} on {task_name} ===")
            
            accuracy_results[arch][task_name] = []
            
            # Setup Training Functions with Hyperparameters
            if arch == "linear":
                train_fn = lambda X, Y: train_ridge_probe(X, Y, lambda_=0.1, epochs=2000, lr=0.01)
                test_fn = test_probe_ridge
            elif arch == "mlp":
                train_fn = lambda X, Y: train_mlp_probe(X, Y.long(), epochs=2000, lr=0.001)
                test_fn = lambda X, Y, m: test_probe_mlp(X, Y.long(), m)
            elif arch == "logistic":
                train_fn = lambda X, Y: train_logistic_probe(X, Y.long(), epochs=2000, lr=0.001)
                test_fn = lambda X, Y, m: test_probe_logistic(X, Y.long(), m)
            elif arch == "circular":
                train_fn = lambda X, Y: train_circular_probe(X, Y, epochs=2000, lr=0.001)
                test_fn = test_probe_circular
            
            best_acc = 0.0
            best_layer_idx = 0
            best_model = None

            for layer_idx in tqdm(range(num_layers)):
                seed_everything(args.seed)

                # Prepare Data
                X_train, Y_train = prepare_data_for_layer(id_to_hidden, layer_idx, train_meta, value_func, device)
                X_test, Y_test = prepare_data_for_layer(id_to_hidden, layer_idx, test_meta, value_func, device)

                # Train & Test
                probe_model = train_fn(X_train, Y_train)
                acc = test_fn(X_test, Y_test, probe_model)

                # Compute precision, recall, F1 (macro-averaged)
                y_pred = get_probe_predictions(probe_model, X_test, arch)
                y_true = Y_test.long().cpu().numpy()
                if y_pred is not None:
                    prec, rec, f1, _ = precision_recall_fscore_support(
                        y_true, y_pred, average="macro", zero_division=0
                    )
                else:
                    prec, rec, f1 = 0.0, 0.0, 0.0

                accuracy_results[arch][task_name].append(float(acc))
                print(f"Layer {layer_idx}: acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}  f1={f1:.4f}")

                # Record Metadata
                results_by_task[task_name]["meta"].append({
                    "architecture": arch,
                    "task": task_name,
                    "layer": layer_idx,
                    "accuracy": float(acc),
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1": float(f1),
                    "type": "probe"
                })

                # Check Best for this specific task
                if acc > results_by_task[task_name]["best"]['score']:
                    results_by_task[task_name]["best"]['score'] = acc
                    results_by_task[task_name]["best"]['model'] = clone_probe_to_cpu(probe_model)
                    results_by_task[task_name]["best"]['filename'] = f"{arch}_{data_name}_{model_tag}_{task_name}_best_layer_{layer_idx}.pt"
                    results_by_task[task_name]["best"]['architecture'] = arch
                    results_by_task[task_name]["best"]['layer_idx'] = layer_idx

                del X_train, Y_train, X_test, Y_test, probe_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            print(f"Best Accuracy for {arch} on {task_name}: {max(accuracy_results[arch][task_name]):.4f}")


    # 2. Train Error Detectors
    if error_detectors_to_run:
        print(f"\n=== Training error detectors ===")
    
    error_results = {}
    
    for det_type in error_detectors_to_run:
        print(f"\n--- Training {det_type} error detector ---")

        error_results[det_type] = []
        
        best_f1 = 0.0
        best_layer = 0
        best_det_model = None
        
        for layer_idx in tqdm(range(num_layers)):
            seed_everything(args.seed)
            
            X_train, Y_pred_train, Y_true_train, Y_binary_train = prepare_error_data_for_layer(id_to_hidden, layer_idx, train_meta, device)
            X_test, Y_pred_test, Y_true_test, Y_binary_test = prepare_error_data_for_layer(id_to_hidden, layer_idx, test_meta, device)
            
            if det_type == "mlp":
                 model = train_mlp_error_detector(X_train, Y_binary_train.long(), epochs=2000, lr=0.001)
                 acc, prec, rec, f1 = test_mlp_error_detector(X_test, Y_binary_test.long(), model)
            elif det_type == "circular_jointly":
                 model = train_circular_error_detector_jointly(X_train, Y_binary_train, epochs=2000, lr=0.001)
                 acc, prec, rec, f1 = test_circular_error_detector_jointly(X_test, Y_binary_test, model)
            elif det_type == "logistic_seperately":
                 model = train_logistic_error_detector_seperately(X_train, Y_pred_train.long(), Y_true_train.long(), epochs=2000, lr=0.001)
                 acc, prec, rec, f1 = test_logistic_error_detector_seperately(X_test, Y_pred_test.long(), Y_true_test.long(), model)
            elif det_type == "circular_seperately":
                 model = train_circular_error_detector_seperately(X_train, Y_pred_train, Y_true_train, epochs=2000, lr=0.001)
                 acc, prec, rec, f1 = test_circular_error_detector_seperately(X_test, Y_pred_test, Y_true_test, model)

            error_results[det_type].append(float(f1))
            
            # Record Metadata
            # Record Metadata
            results_by_task["error_detection"]["meta"].append({
                "architecture": det_type,
                "task": "error_detection",
                "layer": layer_idx,
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "type": "error_detector"
            })
            
            # Check Best for error detection per detector type (using F1 to avoid selecting degenerate majority-class models)
            best_per_type = results_by_task["error_detection"]["best_per_type"]
            if det_type not in best_per_type:
                best_per_type[det_type] = {'score': -1.0, 'model': None, 'filename': None, 'architecture': None}
            if f1 > best_per_type[det_type]['score']:
                best_per_type[det_type]['score'] = f1
                best_per_type[det_type]['model'] = clone_probe_to_cpu(model)
                best_per_type[det_type]['filename'] = f"error_detector_{det_type}_{data_name}_{model_tag}_best_layer_{layer_idx}.pt"
                best_per_type[det_type]['architecture'] = det_type
                best_per_type[det_type]['layer_idx'] = layer_idx

            del X_train, Y_pred_train, Y_true_train, Y_binary_train
            del X_test, Y_pred_test, Y_true_test, Y_binary_test, model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"Best F1 for {det_type}: {max(error_results[det_type]):.4f}")

    print("\nTraining Complete.")
    
    # Final Save
    print(f"\n=== Saving Results ===")
    
    for task_key, data in results_by_task.items():
        if not data["meta"]:
            continue
            
        print(f"\n--- Saving for Task: {task_key} ---")
        
        # 1. Save metadata
        # Extract architecture from metadata if available
        arch_name = data["meta"][0]["architecture"] if data["meta"] else "unknown"
        metadata_filename = f"test_{arch_name}_metadata_{task_key}_{data_name}_{model_tag}.json"
        metadata_path = os.path.join(base_folder, metadata_filename)
        with open(metadata_path, 'w') as f:
            json.dump(data["meta"], f, indent=2)
        print(f"Saved metadata to {metadata_path}")
        
        # 2. Save Best Model (for gt_probe and output_probe)
        if task_key != "error_detection" and data.get("best", {}).get('model') is not None:
            best_model_path = os.path.join(base_folder, data["best"]['filename'])
            torch.save(data["best"]['model'], best_model_path)
            print(f"Saved BEST model for {task_key} (Accuracy: {data['best']['score']:.4f}) to {best_model_path}")
        elif task_key != "error_detection":
            print(f"No best model found for {task_key}.")
            
    # 3. Save Best Models and Detailed Results for Each Error Detector Type
    best_per_type = results_by_task["error_detection"].get("best_per_type", {})
    for det_type, best_err in best_per_type.items():
        if best_err['model'] is None:
            print(f"No best model found for error detector: {det_type}.")
            continue
            
        # Save best model
        best_model_path = os.path.join(base_folder, best_err['filename'])
        torch.save(best_err['model'], best_model_path)
        print(f"Saved BEST model for error_detection/{det_type} (F1: {best_err['score']:.4f}) to {best_model_path}")
        
        # Generate detailed results
        print(f"\n=== Generating Detailed Results for Best Error Detector ===")
        print(f"Architecture: {best_err['architecture']}, Layer: {best_err['layer_idx']}, Best F1: {best_err['score']:.4f}")
        
        detailed_results = evaluate_detector_detailed(
            best_err['model'], 
            id_to_hidden, 
            best_err['layer_idx'], 
            test_meta, 
            best_err['architecture'], 
            device
        )
        
        # Save to JSON
        detailed_filename = f"error_detector_detailed_results_{best_err['architecture']}_{data_name}_{model_tag}.json"
        detailed_path = os.path.join(base_folder, detailed_filename)
        with open(detailed_path, 'w') as f:
            json.dump(detailed_results, f, indent=2)
            
        print(f"Saved {len(detailed_results)} detailed results to {detailed_path}")
    
if __name__ == "__main__":
    main()
