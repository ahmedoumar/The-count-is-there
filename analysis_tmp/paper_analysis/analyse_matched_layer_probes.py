"""Compare fixed-layer gt/output probe checkpoints within one isolated run."""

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

from svcca_probe_comparison import preprocess_weight_matrix, svcca_similarity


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
    "requested_k",
    "weight_preprocessing",
    "weight_svcca",
    "weight_svcca_k",
    "weight_all_corrs",
    "gt_numerical_rank",
    "out_numerical_rank",
    "gt_rank_tolerance",
    "out_rank_tolerance",
    "gt_singular_values",
    "out_singular_values",
    "gt_accuracy",
    "out_accuracy",
    "gt_f1",
    "out_f1",
    "gt_majority_baseline",
    "out_majority_baseline",
    "gt_checkpoint",
    "out_checkpoint",
)


def extract_weight_matrix(payload: dict) -> np.ndarray:
    state = payload["state_dict"]
    probe_type = payload["probe_type"]
    if probe_type == "linear":
        return state["w"].float().numpy()[None, :]
    if probe_type == "logistic":
        return state["linear.weight"].float().numpy()
    if probe_type == "mlp":
        return state["fc1.weight"].float().numpy()
    if probe_type == "circular":
        return state["weights.weight"].float().numpy()
    raise ValueError(f"Unsupported probe type: {probe_type}")


def _atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def requested_ranks_from_manifest(manifest: dict) -> dict[str, int]:
    configured = manifest.get("experiment", {}).get("weight_subspace_ranks")
    if not isinstance(configured, dict) or not configured:
        raise ValueError("Run manifest is missing experiment.weight_subspace_ranks.")
    ranks = {}
    for probe_type, value in configured.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Invalid requested rank for {probe_type!r}: {value!r}")
        ranks[probe_type] = value
    return ranks


def analyse(
    run_dir: Path,
    output_csv: Path,
    overwrite: bool,
    analysis_run_id: str | None = None,
    output_run: Path | None = None,
) -> None:
    run_dir = run_dir.resolve()
    manifest_path = run_dir / "manifest.json"
    index_path = run_dir / "tables/checkpoint_index.csv"
    if not manifest_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("The run manifest or checkpoint index is missing.")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Refusing to analyse incomplete run: status={manifest.get('status')!r}")
    requested_ranks = requested_ranks_from_manifest(manifest)
    experiment = manifest.get("experiment", {})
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
    analysis_run_id = analysis_run_id or manifest["experiment"]["run_id"]
    if output_csv.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_csv}; pass --overwrite to replace it.")

    with index_path.open(newline="") as handle:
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
        if target in grouped[_index_key(row)]:
            raise ValueError(f"Duplicate target for key {_index_key(row)}: {target}")
        grouped[_index_key(row)][target] = row

    results = []
    for key in sorted(grouped, key=lambda value: (int(value[0]), *value[1:])):
        targets = grouped[key]
        if set(targets) != {"gt_probe", "output_probe"}:
            raise ValueError(f"Incomplete matched pair for {key}: targets={sorted(targets)}")
        gt_row = targets["gt_probe"]
        out_row = targets["output_probe"]
        gt_path = run_dir / gt_row["checkpoint"]
        out_path = run_dir / out_row["checkpoint"]
        gt_payload = torch.load(gt_path, map_location="cpu", weights_only=False)
        out_payload = torch.load(out_path, map_location="cpu", weights_only=False)
        _validate_payload(gt_payload, gt_row, "gt_probe")
        _validate_payload(out_payload, out_row, "output_probe")

        probe_type = gt_row["probe_type"]
        if probe_type not in requested_ranks:
            raise ValueError(f"Manifest has no requested rank for probe type {probe_type!r}.")
        requested_k = requested_ranks[probe_type]
        gt_weights, gt_preprocessing = preprocess_weight_matrix(
            extract_weight_matrix(gt_payload), probe_type
        )
        out_weights, out_preprocessing = preprocess_weight_matrix(
            extract_weight_matrix(out_payload), probe_type
        )
        if gt_preprocessing != out_preprocessing:
            raise ValueError(f"Preprocessing mismatch for {key}")
        comparison = svcca_similarity(gt_weights, out_weights, k=requested_k)
        if "error" in comparison or not np.isfinite(comparison["mean_corr"]):
            raise RuntimeError(f"Weight comparison failed for {key}: {comparison.get('error')}")
        gt_svd = comparison["a_svd"]
        out_svd = comparison["b_svd"]
        results.append(
            {
                "run_id": analysis_run_id,
                "source_run_id": gt_row["run_id"],
                "seed": int(gt_row["seed"]),
                "split_seed": int(gt_row["split_seed"]),
                "init_seed": int(gt_row["init_seed"]),
                "model": gt_row["model"],
                "dataset": gt_row["dataset"],
                "probe_type": probe_type,
                "layer": int(gt_row["layer"]),
                "relative_depth": float(gt_row["relative_depth"]),
                "requested_k": requested_k,
                "weight_preprocessing": gt_preprocessing,
                "weight_svcca": comparison["mean_corr"],
                "weight_svcca_k": comparison["k_used"],
                "weight_all_corrs": json.dumps(comparison["all_corrs"], separators=(",", ":")),
                "gt_numerical_rank": gt_svd["numerical_rank"],
                "out_numerical_rank": out_svd["numerical_rank"],
                "gt_rank_tolerance": gt_svd["rank_tolerance"],
                "out_rank_tolerance": out_svd["rank_tolerance"],
                "gt_singular_values": json.dumps(
                    gt_svd["singular_values"].tolist(), separators=(",", ":")
                ),
                "out_singular_values": json.dumps(
                    out_svd["singular_values"].tolist(), separators=(",", ":")
                ),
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
    analysis_metadata = {
        "metric": "mean cosine of principal angles between truncated weight row spaces",
        "legacy_figure_label": "Weight-SVCCA",
        "requested_k_by_probe": requested_ranks,
        "analysis_type": "same-layer paired GT-vs-output initialization-controlled Weight-SVCCA",
        "pair_count": len(results),
        "all_pairs_same_layer": True,
        "fixed_split_seed": fixed_split_seed,
        "initialization_seeds": list(initialization_seeds),
        "pairing_policy": "GT and output probes share model, dataset, layer, split, architecture, training recipe, and initialization seed; only target labels differ",
        "logistic_preprocessing": "subtract mean class-weight vector before SVD",
        "mlp_weight_scope": "fc1.weight row space only; not the complete MLP function",
        "svd_dtype": "float64",
        "rank_rule": "max(shape) * float64_eps * largest_singular_value",
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": _sha256(manifest_path),
        "source_checkpoint_index": str(index_path),
        "source_checkpoint_index_sha256": _sha256(index_path),
    }
    metadata_path = output_csv.with_suffix(".metadata.json")
    _atomic_json(metadata_path, analysis_metadata)
    if output_run is not None:
        output_run = output_run.resolve()
        analysis_manifest = {
            "format_version": 2,
            "run_id": analysis_run_id,
            "status": "complete",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            **analysis_metadata,
            "metric": "Weight-SVCCA",
            "results": str(output_csv.resolve()),
            "results_sha256": _sha256(output_csv),
            "metadata": str(metadata_path.resolve()),
            "metadata_sha256": _sha256(metadata_path),
            "source_run": str(run_dir),
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
            },
        }
        _atomic_json(output_run / "manifest.json", analysis_manifest)

    print(f"Analysed {len(results)} matched-layer pairs.")
    for probe_type in ("linear", "logistic", "mlp", "circular"):
        values = [row["weight_svcca"] for row in results if row["probe_type"] == probe_type]
        if values:
            sample_std = np.std(values, ddof=1) if len(values) > 1 else float("nan")
            print(
                f"  {probe_type:8s} n={len(values):4d} mean={np.mean(values):.4f} "
                f"std={sample_std:.4f}"
            )
    print(f"Results: {output_csv}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-run", type=Path)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--run-id", default="matched_layer_weight_svcca_8layers_v1")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output_run is not None and args.output_csv is not None:
        parser.error("Use either --output-run or --output-csv, not both.")
    if args.output_run is not None:
        args.output_csv = args.output_run / "tables/weight_subspace_results.csv"
    elif args.output_csv is None:
        args.output_csv = args.run_dir / "tables/weight_subspace_results.csv"
    return args


if __name__ == "__main__":
    arguments = parse_args()
    analyse(
        arguments.run_dir,
        arguments.output_csv,
        arguments.overwrite,
        arguments.run_id,
        arguments.output_run,
    )
