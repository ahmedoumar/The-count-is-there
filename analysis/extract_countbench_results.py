#!/usr/bin/env python3
"""
Extract CountBench results from probing_results_SEED_* directories
and format them for the LaTeX table in acl_counting_progress_report.tex
"""

import json
import os
import re
from pathlib import Path
from collections import defaultdict
import numpy as np

# Configuration
# original: WORKSPACE_ROOT = Path("/workspace/Ahmed/arithmetic-error-probing/arithmetic-error-probing")
WORKSPACE_ROOT = Path(__file__).resolve().parents[1] / "scripts"
SEEDS = [6, 24, 42]
MODELS = [
    "InternVL2-1B",
    "InternVL2-4B",
    "Qwen3-VL-2B-Instruct",
    "Qwen3-VL-8B-Instruct",
]

DETECTOR_TYPES = [
    "circular_jointly",
    "circular_seperately",
    "logistic_seperately",
    "mlp",
]

WORD_TO_INT = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
}

def parse_response(response):
    """
    Parse model response to extract count
    Same logic as self_correction_counting.py:parse_response
    """
    if not isinstance(response, str):
        return 0
    # Step 1: preferred format {N}
    match = re.search(r"\{(\d+)\}", response)
    if match:
        return int(match.group(1))
    # Step 2: any digit sequence (take last occurrence)
    numbers = re.findall(r"\d+", response)
    if numbers:
        return int(numbers[-1])
    # Step 3: spelled-out number word (e.g. "four objects")
    lower = response.lower()
    for word, val in WORD_TO_INT.items():
        if re.search(rf"\b{word}\b", lower):
            return val
    return 0

def extract_raw_accuracy(seed, model):
    """Extract raw accuracy from model response file"""
    response_file = WORKSPACE_ROOT / f"probing_results_SEED_{seed}" / f"{model}_countbench_responses.json"

    # Also check for testing_samples file to get test set
    testing_file = WORKSPACE_ROOT / f"probing_results_SEED_{seed}" / f"testing_samples_countbench_{model}.json"

    if not response_file.exists():
        return None

    with open(response_file, 'r') as f:
        response_data = json.load(f)

    # Load testing samples to filter only test set
    if testing_file.exists():
        with open(testing_file, 'r') as f:
            test_samples = json.load(f)
        test_ids = {item['id'] for item in test_samples}
    else:
        # If no test samples file, use all data
        test_ids = None

    total = 0
    correct = 0

    for item in response_data:
        # Filter to test set only if we have test_ids
        if test_ids is not None and item['id'] not in test_ids:
            continue

        total += 1
        # Use the same parsing logic as self_correction_counting.py
        predicted = parse_response(item['model_response'])
        ground_truth = item['count']

        if predicted == ground_truth:
            correct += 1

    if total == 0:
        return None

    return 100.0 * correct / total


def extract_correction_accuracy(seed, model, source_type, detector_type=None):
    """
    Extract accuracy from self-correction results

    source_type: 'error_detector_detailed_results', 'naive_baseline_error_detector_detailed_results',
                 or 'random_k_error_detector_detailed_results'
    detector_type: required, specifies which detector was used
    """
    if detector_type is None:
        return None

    # All correction files follow the pattern:
    # self_correction_results__msg_stronger__source_{source_type}_{detector_type}_countbench_{model}.json
    pattern = f"self_correction_results__msg_stronger__source_{source_type}_{detector_type}_countbench_{model}.json"

    correction_file = WORKSPACE_ROOT / f"probing_results_SEED_{seed}" / pattern

    if not correction_file.exists():
        return None

    with open(correction_file, 'r') as f:
        data = json.load(f)

    # Extract accuracy_after from metrics field
    if 'metrics' in data and 'accuracy_after' in data['metrics']:
        return 100.0 * data['metrics']['accuracy_after']

    return None


def main():
    results = {}

    print("=" * 80)
    print("Extracting CountBench Results")
    print("=" * 80)

    for model in MODELS:
        print(f"\n{model}:")
        results[model] = {}

        # 1. Extract Raw Accuracy (averaged over 3 seeds)
        raw_accs = []
        for seed in SEEDS:
            acc = extract_raw_accuracy(seed, model)
            if acc is not None:
                raw_accs.append(acc)
                print(f"  Raw (seed {seed}): {acc:.2f}%")

        if raw_accs:
            results[model]['raw'] = np.mean(raw_accs)
            print(f"  Raw (mean): {results[model]['raw']:.2f}%")
        else:
            results[model]['raw'] = None
            print(f"  Raw: NO DATA")

        # 2. Extract Upper Bound (naive always-reprompt)
        # Average over 3 seeds × 4 detector types
        naive_accs = []
        for seed in SEEDS:
            for detector in DETECTOR_TYPES:
                acc = extract_correction_accuracy(seed, model, 'naive_baseline_error_detector_detailed_results', detector)
                if acc is not None:
                    naive_accs.append(acc)

        if naive_accs:
            results[model]['upper_bound'] = np.mean(naive_accs)
            print(f"  Upper Bound (mean over {len(naive_accs)} runs): {results[model]['upper_bound']:.2f}%")
        else:
            results[model]['upper_bound'] = None
            print(f"  Upper Bound: NO DATA")

        # 3. Extract Random-K
        # Average over 3 seeds × 4 detector types
        random_accs = []
        for seed in SEEDS:
            for detector in DETECTOR_TYPES:
                acc = extract_correction_accuracy(seed, model, 'random_k_error_detector_detailed_results', detector)
                if acc is not None:
                    random_accs.append(acc)

        if random_accs:
            results[model]['random_k'] = np.mean(random_accs)
            print(f"  Random-K (mean over {len(random_accs)} runs): {results[model]['random_k']:.2f}%")
        else:
            results[model]['random_k'] = None
            print(f"  Random-K: NO DATA")

        # 4. Extract Ours (detector-guided)
        # Average over 3 seeds × 4 detector types
        ours_accs = []
        for seed in SEEDS:
            for detector in DETECTOR_TYPES:
                acc = extract_correction_accuracy(seed, model, 'error_detector_detailed_results', detector)
                if acc is not None:
                    ours_accs.append(acc)

        if ours_accs:
            results[model]['ours'] = np.mean(ours_accs)
            print(f"  Ours (mean over {len(ours_accs)} runs): {results[model]['ours']:.2f}%")
        else:
            results[model]['ours'] = None
            print(f"  Ours: NO DATA")

        # Compute Delta
        if results[model]['raw'] is not None and results[model]['ours'] is not None:
            delta = results[model]['ours'] - results[model]['raw']
            results[model]['delta'] = delta
            sign = '+' if delta >= 0 else ''
            print(f"  Delta: {sign}{delta:.2f} pp")
        else:
            results[model]['delta'] = None

    # Generate LaTeX table rows
    print("\n" + "=" * 80)
    print("LaTeX Table Rows (ready to paste)")
    print("=" * 80)
    print()

    for model in MODELS:
        r = results[model]

        # Format model name for display
        if model == "InternVL2-1B":
            display_name = "InternVL2-1B"
        elif model == "InternVL2-4B":
            display_name = "InternVL2-4B"
        elif model == "Qwen3-VL-2B-Instruct":
            display_name = "Qwen3-VL-2B"
        else:  # Qwen3-VL-8B-Instruct
            display_name = "Qwen3-VL-8B"

        # Format values
        if r['raw'] is not None:
            raw_str = f"{r['raw']:.2f}"
        else:
            raw_str = "--"

        if r['upper_bound'] is not None:
            upper_str = f"{r['upper_bound']:.2f}"
        else:
            upper_str = "--"

        if r['random_k'] is not None:
            random_str = f"{r['random_k']:.2f}"
        else:
            random_str = "--"

        if r['ours'] is not None and r['delta'] is not None:
            color = 'posgreen' if r['delta'] >= 0 else 'negred'
            sign = '+' if r['delta'] >= 0 else ''
            ours_str = f"\\textbf{{{r['ours']:.2f}}} (\\textcolor{{{color}}}{{{sign}{r['delta']:.2f}}})"
        else:
            ours_str = "--"

        print(f"& {display_name} & {raw_str} & {upper_str} & {random_str} & {ours_str} \\\\")


if __name__ == "__main__":
    main()
