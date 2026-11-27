"""Compute centered linear Weight-CKA for fixed-layer gt/output probes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from analyse_matched_layer_probes import extract_weight_matrix
from svcca_probe_comparison import preprocess_weight_matrix


RESULT_FIELDS = (
    "run_id",
    "source_run_id",
    "seed",
    "split_seed",
    "init_seed",
    "model",
    "dataset",
    "probe_type",
    "layer",
    "relative_depth",
    "weight_preprocessing",
    "cka_orientation",
    "cka_centering",
    "weight_cka",
    "expected_permutation_cka",
    "weight_cka_minus_permutation_null",
    "weight_cka_adjusted_for_permutation_null",
    "cross_hsic",
    "gt_self_hsic",
    "out_self_hsic",
    "gt_centered_frobenius",
    "out_centered_frobenius",
    "n_input_dimensions",
    "gt_feature_count",
    "out_feature_count",
    "gt_accuracy",
    "out_accuracy",
    "gt_f1",
    "out_f1",
    "gt_majority_baseline",
    "out_majority_baseline",
    "gt_checkpoint",
    "out_checkpoint",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def centered_linear_weight_cka(a_weights: np.ndarray, b_weights: np.ndarray) -> dict:
    """Return linear CKA after treating shared input dimensions as observations."""
    a = np.asarray(a_weights, dtype=np.float64)
    b = np.asarray(b_weights, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected two weight matrices, got {a.shape} and {b.shape}.")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Input dimensions do not match: {a.shape[1]} != {b.shape[1]}.")
    if a.shape[1] < 3:
        raise ValueError("At least three aligned input dimensions are required.")

    x = a.T.copy()
    y = b.T.copy()
    x -= x.mean(axis=0, keepdims=True)
    y -= y.mean(axis=0, keepdims=True)

    cross = x.T @ y
    x_self = x.T @ x
    y_self = y.T @ y
    cross_hsic = float(np.square(cross).sum())
    x_self_hsic = float(np.square(x_self).sum())
    y_self_hsic = float(np.square(y_self).sum())
    denominator = float(np.sqrt(x_self_hsic * y_self_hsic))
    if not np.isfinite(denominator) or denominator <= np.finfo(np.float64).tiny:
        raise ValueError("Centered linear CKA is undefined for a zero-variance weight matrix.")
    score = cross_hsic / denominator
    if not np.isfinite(score) or score < -1e-10 or score > 1 + 1e-10:
        raise ValueError(f"Invalid CKA value: {score}")
    score = float(np.clip(score, 0.0, 1.0))

    x_frobenius_squared = float(np.square(x).sum())
    y_frobenius_squared = float(np.square(y).sum())
    expected_permutation_cross_hsic = (
        x_frobenius_squared * y_frobenius_squared / (x.shape[0] - 1)
    )
    expected_permutation_cka = expected_permutation_cross_hsic / denominator
    if expected_permutation_cka >= 1.0 - np.finfo(np.float64).eps:
        raise ValueError("Permutation-adjusted CKA is undefined when its null is one.")
    score_minus_null = score - expected_permutation_cka
    adjusted_score = score_minus_null / (1.0 - expected_permutation_cka)
    return {
        "cka": score,
        "expected_permutation_cka": expected_permutation_cka,
        "cka_minus_permutation_null": score_minus_null,
        "cka_adjusted_for_permutation_null": adjusted_score,
        "cross_hsic": cross_hsic,
        "a_self_hsic": x_self_hsic,
        "b_self_hsic": y_self_hsic,
        "a_centered_frobenius": float(np.sqrt(x_frobenius_squared)),
        "b_centered_frobenius": float(np.sqrt(y_frobenius_squared)),
        "n_input_dimensions": int(x.shape[0]),
        "a_feature_count": int(x.shape[1]),
        "b_feature_count": int(y.shape[1]),
    }


def compare_weight_cka(
    a_weights: np.ndarray, b_weights: np.ndarray, probe_type: str
) -> dict:
    a, a_preprocessing = preprocess_weight_matrix(a_weights, probe_type)
    b, b_preprocessing = preprocess_weight_matrix(b_weights, probe_type)
    if a_preprocessing != b_preprocessing:
        raise ValueError("Weight preprocessing differs across the matched pair.")
    result = centered_linear_weight_cka(a, b)
    result["weight_preprocessing"] = a_preprocessing
    return result


def _index_key(row: dict) -> tuple[str, ...]:
    return tuple(row[field] for field in ("seed", "model", "dataset", "probe_type", "layer"))


def _validate_payload(payload: dict, index_row: dict, target: str) -> None:
    expected = {
        "run_id": index_row["run_id"],
        "seed": int(index_row["seed"]),
        "model": index_row["model"],
        "dataset": index_row["dataset"],
        "probe_type": index_row["probe_type"],
        "target": target,
        "layer": int(index_row["layer"]),
    }
    actual = {key: payload[key] for key in expected}
    if actual != expected:
        raise ValueError(f"Checkpoint/index metadata mismatch: expected={expected}, actual={actual}")


def analyse(source_run: Path, output_run: Path, run_id: str, overwrite: bool) -> None:
    source_run = source_run.resolve()
    output_run = output_run.resolve()
    source_manifest_path = source_run / "manifest.json"
    source_index_path = source_run / "tables/checkpoint_index.csv"
    if not source_manifest_path.is_file() or not source_index_path.is_file():
        raise FileNotFoundError("The source run manifest or checkpoint index is missing.")
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest.get("status") != "complete":
        raise RuntimeError("Refusing to analyse an incomplete source run.")
    experiment = source_manifest.get("experiment", {})
    if experiment.get("seed_semantics") != "initialization_seed":
        raise ValueError("Source seeds must vary initialization only.")
    fixed_split_seed = experiment.get("fixed_split_seed")
    if not isinstance(fixed_split_seed, int):
        raise ValueError("Source manifest lacks one integer fixed_split_seed.")
    initialization_seeds = tuple(sorted(experiment.get("initialization_seeds", ())))
    if initialization_seeds != (6, 24, 42):
        raise ValueError(f"Unexpected initialization seeds: {initialization_seeds}")
    if not experiment.get("deterministic_algorithms"):
        raise ValueError("Source run did not require deterministic PyTorch operations.")

    output_csv = output_run / "tables/weight_cka_results.csv"
    output_manifest_path = output_run / "manifest.json"
    if output_run.exists() and any(output_run.iterdir()) and not overwrite:
        raise FileExistsError(f"Output run already exists and is nonempty: {output_run}")
    output_run.mkdir(parents=True, exist_ok=True)

    with source_index_path.open(newline="") as handle:
        index_rows = list(csv.DictReader(handle))
    if {int(row["split_seed"]) for row in index_rows} != {fixed_split_seed}:
        raise ValueError("Checkpoint index does not use exactly the fixed split.")
    if {int(row["init_seed"]) for row in index_rows} != set(initialization_seeds):
        raise ValueError("Checkpoint index has unexpected initialization seeds.")
    if any(int(row["seed"]) != int(row["init_seed"]) for row in index_rows):
        raise ValueError("The seed alias must equal init_seed.")
    grouped: dict[tuple[str, ...], dict[str, dict]] = defaultdict(dict)
    for row in index_rows:
        target = row["target"]
        key = _index_key(row)
        if target in grouped[key]:
            raise ValueError(f"Duplicate target for key {key}: {target}")
        grouped[key][target] = row

    results = []
    for key in sorted(grouped, key=lambda value: (int(value[0]), *value[1:])):
        targets = grouped[key]
        if set(targets) != {"gt_probe", "output_probe"}:
            raise ValueError(f"Incomplete matched pair for {key}: {sorted(targets)}")
        gt_row = targets["gt_probe"]
        out_row = targets["output_probe"]
        gt_path = source_run / gt_row["checkpoint"]
        out_path = source_run / out_row["checkpoint"]
        gt_payload = torch.load(gt_path, map_location="cpu", weights_only=False)
        out_payload = torch.load(out_path, map_location="cpu", weights_only=False)
        _validate_payload(gt_payload, gt_row, "gt_probe")
        _validate_payload(out_payload, out_row, "output_probe")
        probe_type = gt_row["probe_type"]
        comparison = compare_weight_cka(
            extract_weight_matrix(gt_payload), extract_weight_matrix(out_payload), probe_type
        )
        results.append(
            {
                "run_id": run_id,
                "source_run_id": gt_row["run_id"],
                "seed": int(gt_row["seed"]),
                "split_seed": int(gt_row["split_seed"]),
                "init_seed": int(gt_row["init_seed"]),
                "model": gt_row["model"],
                "dataset": gt_row["dataset"],
                "probe_type": probe_type,
                "layer": int(gt_row["layer"]),
                "relative_depth": float(gt_row["relative_depth"]),
                "weight_preprocessing": comparison["weight_preprocessing"],
                "cka_orientation": "input_dimensions_by_probe_units",
                "cka_centering": "feature_columns_centered_over_input_dimensions",
                "weight_cka": comparison["cka"],
                "expected_permutation_cka": comparison["expected_permutation_cka"],
                "weight_cka_minus_permutation_null": comparison[
                    "cka_minus_permutation_null"
                ],
                "weight_cka_adjusted_for_permutation_null": comparison[
                    "cka_adjusted_for_permutation_null"
                ],
                "cross_hsic": comparison["cross_hsic"],
                "gt_self_hsic": comparison["a_self_hsic"],
                "out_self_hsic": comparison["b_self_hsic"],
                "gt_centered_frobenius": comparison["a_centered_frobenius"],
                "out_centered_frobenius": comparison["b_centered_frobenius"],
                "n_input_dimensions": comparison["n_input_dimensions"],
                "gt_feature_count": comparison["a_feature_count"],
                "out_feature_count": comparison["b_feature_count"],
                "gt_accuracy": float(gt_row["accuracy"]),
                "out_accuracy": float(out_row["accuracy"]),
                "gt_f1": float(gt_row["f1"]),
                "out_f1": float(out_row["f1"]),
                "gt_majority_baseline": float(gt_row["majority_baseline"]),
                "out_majority_baseline": float(out_row["majority_baseline"]),
                "gt_checkpoint": gt_row["checkpoint"],
                "out_checkpoint": out_row["checkpoint"],
            }
        )

    expected = len(index_rows) // 2
    if len(index_rows) % 2 or len(results) != expected:
        raise RuntimeError(f"Expected {expected} complete pairs, produced {len(results)}.")
    _atomic_csv(output_csv, results)
    manifest = {
        "format_version": 1,
        "run_id": run_id,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "same-layer paired GT-vs-output initialization-controlled Weight-CKA",
        "metric": "centered linear Weight-CKA",
        "formula": "||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F ||Y_c^T Y_c||_F)",
        "orientation": "X=W_gt^T and Y=W_out^T; shared input dimensions are observations",
        "centering": "subtract each feature column mean over input dimensions",
        "truncation": "none",
        "finite_sample_control": {
            "name": "exact expected CKA under a uniform permutation of aligned input dimensions",
            "formula": "(||X_c||_F^2 ||Y_c||_F^2 / (n-1)) / (||X_c^T X_c||_F ||Y_c^T Y_c||_F)",
            "reported_columns": [
                "expected_permutation_cka",
                "weight_cka_minus_permutation_null",
                "weight_cka_adjusted_for_permutation_null",
            ],
        },
        "logistic_preprocessing": "subtract mean class-weight vector before transpose and CKA",
        "mlp_weight_scope": "fc1.weight only; not the complete nonlinear function",
        "pair_count": len(results),
        "all_pairs_same_layer": True,
        "fixed_split_seed": fixed_split_seed,
        "initialization_seeds": list(initialization_seeds),
        "pairing_policy": "GT and output probes share model, dataset, layer, split, architecture, training recipe, and initialization seed; only target labels differ",
        "source_run": str(source_run),
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": _sha256(source_manifest_path),
        "source_checkpoint_index": str(source_index_path),
        "source_checkpoint_index_sha256": _sha256(source_index_path),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "results": str(output_csv),
        "results_sha256": _sha256(output_csv),
    }
    _atomic_json(output_manifest_path, manifest)
    print(f"Analysed {len(results)} matched-layer pairs with centered linear Weight-CKA.")
    for probe_type in ("linear", "logistic", "mlp", "circular"):
        values = [row["weight_cka"] for row in results if row["probe_type"] == probe_type]
        print(
            f"  {probe_type:8s} n={len(values):4d} mean={np.mean(values):.4f} "
            f"std={np.std(values, ddof=1):.4f}"
        )
    print(f"Results: {output_csv}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--run-id", default="matched_layer_weight_cka_8layers_v1")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    analyse(arguments.source_run, arguments.output_run, arguments.run_id, arguments.overwrite)
