"""Measure same-layer probe sensitivity to initialization with a fixed data split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from analyse_matched_layer_probes import extract_weight_matrix, requested_ranks_from_manifest
from svcca_probe_comparison import _svd_basis, preprocess_weight_matrix


PAIR_FIELDS = (
    "run_id",
    "source_run_id",
    "model",
    "dataset",
    "probe_type",
    "layer",
    "relative_depth",
    "comparison_type",
    "target",
    "initialization_seed_a",
    "initialization_seed_b",
    "split_seed",
    "same_split",
    "only_initialization_differs",
    "requested_k",
    "weight_preprocessing",
    "weight_svcca",
    "weight_svcca_k",
    "weight_svcca_all_corrs",
    "numerical_rank_a",
    "numerical_rank_b",
    "weight_cka",
    "expected_permutation_cka",
    "weight_cka_minus_permutation_null",
    "weight_cka_adjusted_for_permutation_null",
    "accuracy_a",
    "accuracy_b",
    "f1_a",
    "f1_b",
    "checkpoint_a",
    "checkpoint_b",
)

SUMMARY_PREFIXES = ("gt_gt", "output_output")
METRICS = ("weight_svcca", "weight_cka")
SUMMARY_FIELDS = (
    "run_id",
    "source_run_id",
    "model",
    "dataset",
    "probe_type",
    "layer",
    "relative_depth",
    "split_seed",
    "requested_k",
    "weight_preprocessing",
    "n_initialization_pairs",
    *(
        f"{prefix}_{metric}_{statistic}"
        for metric in METRICS
        for prefix in SUMMARY_PREFIXES
        for statistic in ("mean", "sample_sd", "min", "max")
    ),
)
FIXED_FIELDS = ("model", "dataset", "probe_type", "layer")
COMPARISON_TYPES = (
    "gt_gt_different_initialization",
    "output_output_different_initialization",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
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


def comparison_plan(initialization_seeds: tuple[int, ...]) -> list[dict]:
    seeds = tuple(sorted(initialization_seeds))
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError(f"Expected at least two unique initialization seeds, got {seeds}.")
    plan = []
    for target, comparison_type in (
        ("gt_probe", "gt_gt_different_initialization"),
        ("output_probe", "output_output_different_initialization"),
    ):
        for seed_a, seed_b in combinations(seeds, 2):
            plan.append(
                {
                    "comparison_type": comparison_type,
                    "target": target,
                    "initialization_seed_a": seed_a,
                    "initialization_seed_b": seed_b,
                }
            )
    return plan


def _validate_payload(payload: dict, row: dict, fixed_split_seed: int) -> None:
    expected = {
        "run_id": row["run_id"],
        "seed": int(row["seed"]),
        "split_seed": fixed_split_seed,
        "init_seed": int(row["init_seed"]),
        "model": row["model"],
        "dataset": row["dataset"],
        "probe_type": row["probe_type"],
        "target": row["target"],
        "layer": int(row["layer"]),
    }
    actual = {field: payload[field] for field in expected}
    if actual != expected:
        raise ValueError(f"Checkpoint/index mismatch: expected={expected}, actual={actual}")


def prepare_weight_matrix(weights: np.ndarray, requested_k: int) -> dict:
    weights = np.asarray(weights, dtype=np.float64)
    svd = _svd_basis(weights, requested_k)
    x = weights.T.copy()
    if x.shape[0] < 3:
        raise ValueError("At least three aligned input dimensions are required for CKA.")
    x -= x.mean(axis=0, keepdims=True)
    self_hsic = float(np.square(x.T @ x).sum())
    frobenius_squared = float(np.square(x).sum())
    if not np.isfinite(self_hsic) or self_hsic <= np.finfo(np.float64).tiny:
        raise ValueError("Centered linear CKA is undefined for a zero-variance matrix.")
    return {
        "svd": svd,
        "cka_features": x,
        "cka_self_hsic": self_hsic,
        "cka_frobenius_squared": frobenius_squared,
    }


def compare_prepared_svcca(a: dict, b: dict) -> dict:
    basis_a = a["svd"]["basis"]
    basis_b = b["svd"]["basis"]
    k_used = min(basis_a.shape[1], basis_b.shape[1])
    if k_used < 1:
        raise ValueError("Weight-SVCCA is undefined for a zero-rank matrix.")
    singular_values = np.linalg.svd(
        basis_a[:, :k_used].T @ basis_b[:, :k_used], compute_uv=False
    )
    if np.any(singular_values > 1.0 + 1e-10):
        raise ValueError(f"Principal-angle cosine exceeded one: {singular_values.max()}")
    singular_values = np.clip(singular_values, 0.0, 1.0)
    return {
        "weight_svcca": float(singular_values.mean()),
        "weight_svcca_k": int(k_used),
        "weight_svcca_all_corrs": [float(value) for value in singular_values],
    }


def compare_prepared_cka(a: dict, b: dict) -> dict:
    x = a["cka_features"]
    y = b["cka_features"]
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"CKA observation dimensions differ: {x.shape[0]} != {y.shape[0]}.")
    cross_hsic = float(np.square(x.T @ y).sum())
    denominator = float(np.sqrt(a["cka_self_hsic"] * b["cka_self_hsic"]))
    score = cross_hsic / denominator
    if not np.isfinite(score) or score < -1e-10 or score > 1.0 + 1e-10:
        raise ValueError(f"Invalid CKA value: {score}")
    score = float(np.clip(score, 0.0, 1.0))
    expected_null = (
        a["cka_frobenius_squared"]
        * b["cka_frobenius_squared"]
        / (x.shape[0] - 1)
        / denominator
    )
    if expected_null >= 1.0 - np.finfo(np.float64).eps:
        raise ValueError("Permutation-adjusted CKA is undefined when its null is one.")
    difference = score - expected_null
    return {
        "weight_cka": score,
        "expected_permutation_cka": expected_null,
        "weight_cka_minus_permutation_null": difference,
        "weight_cka_adjusted_for_permutation_null": difference / (1.0 - expected_null),
    }


def summarize_pair_rows(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["comparison_type"]].append(row)
    if set(grouped) != set(COMPARISON_TYPES):
        raise ValueError(f"Incomplete comparison groups: {sorted(grouped)}")
    pair_counts = {len(values) for values in grouped.values()}
    if len(pair_counts) != 1:
        raise ValueError(f"Unbalanced initialization-pair counts: {sorted(pair_counts)}")
    summary = {"n_initialization_pairs": pair_counts.pop()}
    type_to_prefix = dict(zip(COMPARISON_TYPES, SUMMARY_PREFIXES))
    for comparison_type, prefix in type_to_prefix.items():
        for metric in METRICS:
            values = np.asarray(
                [float(row[metric]) for row in grouped[comparison_type]], dtype=float
            )
            summary[f"{prefix}_{metric}_mean"] = float(values.mean())
            summary[f"{prefix}_{metric}_sample_sd"] = float(values.std(ddof=1))
            summary[f"{prefix}_{metric}_min"] = float(values.min())
            summary[f"{prefix}_{metric}_max"] = float(values.max())
    return summary


def _fixed_key(row: dict) -> tuple[str, ...]:
    return (
        row["model"],
        row["dataset"],
        row["probe_type"],
        int(row["layer"]),
    )


def _validate_fixed_inputs(source_run: Path, fixed_split_seed: int) -> dict:
    path = source_run / "tables/input_fingerprints.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing input fingerprint table: {path}")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Input fingerprint table is empty.")
    seeds = {int(row["seed"]) for row in rows}
    if seeds != {fixed_split_seed}:
        raise ValueError(f"Expected only split seed {fixed_split_seed}, found {sorted(seeds)}.")
    keys = [(row["model"], row["dataset"], row["kind"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate fixed input fingerprints detected.")
    return {
        "row_count": len(rows),
        "table": str(path),
        "sha256": _sha256(path),
    }


def analyse(source_run: Path, output_run: Path, run_id: str, overwrite: bool) -> None:
    source_run = source_run.resolve()
    output_run = output_run.resolve()
    manifest_path = source_run / "manifest.json"
    index_path = source_run / "tables/checkpoint_index.csv"
    if not manifest_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("The source run manifest or checkpoint index is missing.")
    source_manifest = json.loads(manifest_path.read_text())
    if source_manifest.get("status") != "complete":
        raise RuntimeError("Refusing to analyse an incomplete source run.")
    experiment = source_manifest["experiment"]
    if experiment.get("seed_semantics") != "initialization_seed":
        raise ValueError("Source seeds must vary initialization only.")
    fixed_split_seed = experiment.get("fixed_split_seed")
    if not isinstance(fixed_split_seed, int):
        raise ValueError("Source manifest lacks one integer fixed_split_seed.")
    if not experiment.get("deterministic_algorithms"):
        raise ValueError("Source run did not require deterministic PyTorch operations.")
    initialization_seeds = tuple(sorted(experiment["initialization_seeds"]))
    plan = comparison_plan(initialization_seeds)
    requested_ranks = requested_ranks_from_manifest(source_manifest)
    input_audit = _validate_fixed_inputs(source_run, fixed_split_seed)

    pairwise_path = output_run / "tables/pairwise_weight_similarity.csv"
    summary_path = output_run / "tables/reliability_summary.csv"
    manifest_output = output_run / "manifest.json"
    if output_run.exists() and any(output_run.iterdir()) and not overwrite:
        raise FileExistsError(f"Output run exists and is nonempty: {output_run}")
    output_run.mkdir(parents=True, exist_ok=True)

    with index_path.open(newline="") as handle:
        index_rows = list(csv.DictReader(handle))
    required_index_fields = {"seed", "split_seed", "init_seed", *FIXED_FIELDS, "target"}
    if index_rows and not required_index_fields.issubset(index_rows[0]):
        missing = required_index_fields.difference(index_rows[0])
        raise ValueError(f"Checkpoint index lacks fields: {sorted(missing)}")
    if {int(row["split_seed"]) for row in index_rows} != {fixed_split_seed}:
        raise ValueError("Checkpoint index does not use exactly one fixed split.")
    if any(int(row["seed"]) != int(row["init_seed"]) for row in index_rows):
        raise ValueError("The legacy seed alias must equal init_seed in this run.")

    grouped: dict[tuple[str, ...], dict[tuple[str, int], dict]] = defaultdict(dict)
    for row in index_rows:
        key = _fixed_key(row)
        member = (row["target"], int(row["init_seed"]))
        if member in grouped[key]:
            raise ValueError(f"Duplicate target/initialization for {key}: {member}")
        grouped[key][member] = row
    expected_members = {
        (target, seed)
        for target in ("gt_probe", "output_probe")
        for seed in initialization_seeds
    }

    pairwise_rows = []
    fixed_groups = sorted(grouped)
    for group_index, key in enumerate(fixed_groups, start=1):
        indexed = grouped[key]
        if set(indexed) != expected_members:
            raise ValueError(f"Incomplete initialization/target grid for {key}: {sorted(indexed)}")
        relative_depths = {float(row["relative_depth"]) for row in indexed.values()}
        input_dims = {int(row["input_dim"]) for row in indexed.values()}
        train_sizes = {int(row["n_train"]) for row in indexed.values()}
        test_sizes = {int(row["n_test"]) for row in indexed.values()}
        if any(len(values) != 1 for values in (relative_depths, input_dims, train_sizes, test_sizes)):
            raise ValueError(f"Training data metadata differs within {key}.")
        relative_depth = next(iter(relative_depths))
        probe_type = key[2]
        requested_k = requested_ranks[probe_type]
        prepared = {}
        preprocessing_names = set()
        for member, index_row in indexed.items():
            checkpoint_path = source_run / index_row["checkpoint"]
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            _validate_payload(payload, index_row, fixed_split_seed)
            weights, preprocessing = preprocess_weight_matrix(
                extract_weight_matrix(payload), probe_type
            )
            preprocessing_names.add(preprocessing)
            prepared[member] = prepare_weight_matrix(weights, requested_k)
        if len(preprocessing_names) != 1:
            raise ValueError(f"Preprocessing differs within {key}: {preprocessing_names}")
        preprocessing = preprocessing_names.pop()

        for specification in plan:
            member_a = (specification["target"], specification["initialization_seed_a"])
            member_b = (specification["target"], specification["initialization_seed_b"])
            index_a = indexed[member_a]
            index_b = indexed[member_b]
            svcca = compare_prepared_svcca(prepared[member_a], prepared[member_b])
            cka = compare_prepared_cka(prepared[member_a], prepared[member_b])
            pairwise_rows.append(
                {
                    "run_id": run_id,
                    "source_run_id": index_a["run_id"],
                    "model": key[0],
                    "dataset": key[1],
                    "probe_type": probe_type,
                    "layer": int(key[3]),
                    "relative_depth": relative_depth,
                    **specification,
                    "split_seed": fixed_split_seed,
                    "same_split": True,
                    "only_initialization_differs": True,
                    "requested_k": requested_k,
                    "weight_preprocessing": preprocessing,
                    **svcca,
                    "weight_svcca_all_corrs": json.dumps(
                        svcca["weight_svcca_all_corrs"], separators=(",", ":")
                    ),
                    "numerical_rank_a": prepared[member_a]["svd"]["numerical_rank"],
                    "numerical_rank_b": prepared[member_b]["svd"]["numerical_rank"],
                    **cka,
                    "accuracy_a": float(index_a["accuracy"]),
                    "accuracy_b": float(index_b["accuracy"]),
                    "f1_a": float(index_a["f1"]),
                    "f1_b": float(index_b["f1"]),
                    "checkpoint_a": index_a["checkpoint"],
                    "checkpoint_b": index_b["checkpoint"],
                }
            )
        if group_index % 20 == 0 or group_index == len(fixed_groups):
            print(f"Processed {group_index}/{len(fixed_groups)} fixed layer/probe groups", flush=True)

    expected_pair_count = len(fixed_groups) * len(plan)
    if len(pairwise_rows) != expected_pair_count:
        raise RuntimeError(
            f"Expected {expected_pair_count} pairwise rows, produced {len(pairwise_rows)}."
        )

    rows_by_key = defaultdict(list)
    for row in pairwise_rows:
        rows_by_key[_fixed_key(row)].append(row)
    summary_rows = []
    for key in fixed_groups:
        rows = rows_by_key[key]
        first = rows[0]
        summary_rows.append(
            {
                "run_id": run_id,
                "source_run_id": first["source_run_id"],
                "model": key[0],
                "dataset": key[1],
                "probe_type": key[2],
                "layer": int(key[3]),
                "relative_depth": float(first["relative_depth"]),
                "split_seed": fixed_split_seed,
                "requested_k": int(first["requested_k"]),
                "weight_preprocessing": first["weight_preprocessing"],
                **summarize_pair_rows(rows),
            }
        )

    _atomic_csv(pairwise_path, PAIR_FIELDS, pairwise_rows)
    _atomic_csv(summary_path, SUMMARY_FIELDS, summary_rows)
    counts = Counter(row["comparison_type"] for row in pairwise_rows)
    manifest = {
        "format_version": 2,
        "run_id": run_id,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "same-layer initialization-only within-target probe reliability",
        "fixed_split_seed": fixed_split_seed,
        "initialization_seeds": list(initialization_seeds),
        "controlled_variables": "model, dataset, examples and order, activations, layer, target, architecture, optimizer, hyperparameters, epochs, evaluation split, metric, and software",
        "only_varied_factor": "probe parameter initialization seed",
        "comparisons": "GT-GT and output-output only; all unordered unequal-initialization pairs",
        "primary_estimands": "mean pairwise GT-GT similarity and mean pairwise output-output similarity at each fixed model/dataset/probe/layer",
        "dependence_caveat": "the three pairwise values from three initializations share fitted probes and are descriptive repeated comparisons, not independent replicates",
        "retraining": "all source probes trained on the same seed-42 split with initialization seeds 6, 24, and 42",
        "fixed_group_count": len(fixed_groups),
        "pairwise_count": len(pairwise_rows),
        "summary_count": len(summary_rows),
        "comparison_counts": dict(sorted(counts.items())),
        "same_layer_only": True,
        "input_identity_audit": input_audit,
        "determinism": {
            "torch_deterministic_algorithms": experiment["deterministic_algorithms"],
            "cublas_workspace_config": experiment.get("cublas_workspace_config"),
            "full_batch_training": True,
            "dropout": False,
        },
        "weight_svcca": {
            "definition": "mean principal-angle cosine between weight row spaces",
            "requested_k_by_probe": requested_ranks,
            "rank_rule": "max(shape) * float64_eps * largest_singular_value",
        },
        "weight_cka": {
            "definition": "centered linear CKA with X=W_a^T and Y=W_b^T",
            "truncation": "none",
            "finite_sample_control": "exact expected CKA under uniform permutation of aligned input dimensions",
        },
        "logistic_preprocessing": "subtract mean class-weight vector before either metric",
        "circular_scope": "complete two-dimensional weight plane",
        "mlp_scope": "fc1.weight only; not the complete nonlinear function",
        "source_run": str(source_run),
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": _sha256(manifest_path),
        "source_checkpoint_index": str(index_path),
        "source_checkpoint_index_sha256": _sha256(index_path),
        "pairwise_results": str(pairwise_path),
        "pairwise_results_sha256": _sha256(pairwise_path),
        "summary_results": str(summary_path),
        "summary_results_sha256": _sha256(summary_path),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }
    _atomic_json(manifest_output, manifest)
    print(f"Wrote {len(pairwise_rows)} pairwise comparisons and {len(summary_rows)} summaries.")
    print(f"Pairwise: {pairwise_path}")
    print(f"Summary: {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--run-id", default="matched_layer_weight_reliability_8layers_v1")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    analyse(arguments.source_run, arguments.output_run, arguments.run_id, arguments.overwrite)
