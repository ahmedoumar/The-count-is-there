"""Merge disjoint model shards from one matched-layer probe experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from train_matched_layer_probes import INDEX_FIELDS, INPUT_FIELDS, MODELS, TARGETS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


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


def _shared_experiment(experiment: dict) -> dict:
    shared = deepcopy(experiment)
    shared.pop("models")
    shared.pop("layer_schedule")
    return shared


def merge(shards: list[Path], output_run: Path, overwrite: bool) -> None:
    shards = [path.resolve() for path in shards]
    output_run = output_run.resolve()
    if len(shards) < 2 or len(set(shards)) != len(shards):
        raise ValueError("Expected at least two unique shard directories.")
    if output_run.exists() and any(output_run.iterdir()) and not overwrite:
        raise FileExistsError(f"Output run exists and is nonempty: {output_run}")

    records = []
    seen_models = set()
    reference_shared = None
    reference_run_id = None
    combined_layers = {}
    combined_rows = []
    combined_inputs = []
    for shard in shards:
        manifest_path = shard / "manifest.json"
        index_path = shard / "tables/checkpoint_index.csv"
        inputs_path = shard / "tables/input_fingerprints.csv"
        if not all(path.is_file() for path in (manifest_path, index_path, inputs_path)):
            raise FileNotFoundError(f"Shard is missing a manifest or table: {shard}")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") != "complete":
            raise RuntimeError(f"Refusing to merge incomplete shard: {shard}")
        experiment = manifest["experiment"]
        models = experiment["models"]
        if len(models) != 1:
            raise ValueError(f"Each shard must contain one model: {shard}")
        model = models[0]
        if model in seen_models:
            raise ValueError(f"Model appears in more than one shard: {model}")
        seen_models.add(model)
        shared = _shared_experiment(experiment)
        if reference_shared is None:
            reference_shared = shared
            reference_run_id = experiment["run_id"]
        elif shared != reference_shared:
            raise ValueError(f"Experimental configuration differs in shard: {shard}")
        if experiment["run_id"] != reference_run_id:
            raise ValueError("Shard run IDs differ.")
        combined_layers.update(experiment["layer_schedule"])

        index_rows = _read_csv(index_path)
        if len(index_rows) != manifest["checkpoint_count"]:
            raise ValueError(f"Checkpoint count mismatch in shard: {shard}")
        for row in index_rows:
            if row["model"] != model:
                raise ValueError(f"Unexpected model in checkpoint index: {row['model']}")
            relative_checkpoint = Path(row["checkpoint"])
            if relative_checkpoint.is_absolute():
                raise ValueError(f"Shard checkpoint path must be relative: {relative_checkpoint}")
            checkpoint = shard / relative_checkpoint
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            consolidated = output_run / relative_checkpoint
            consolidated.parent.mkdir(parents=True, exist_ok=True)
            if consolidated.exists():
                if not os.path.samefile(checkpoint, consolidated):
                    raise FileExistsError(f"Conflicting consolidated checkpoint: {consolidated}")
            else:
                os.link(checkpoint, consolidated)
            row = dict(row)
            row["checkpoint"] = str(relative_checkpoint)
            combined_rows.append(row)
        input_rows = _read_csv(inputs_path)
        if any(row["model"] != model for row in input_rows):
            raise ValueError(f"Unexpected model in input table: {shard}")
        combined_inputs.extend(input_rows)
        records.append(
            {
                "model": model,
                "shard_name": shard.name,
                "manifest_sha256": _sha256(manifest_path),
                "checkpoint_index_sha256": _sha256(index_path),
                "input_fingerprints_sha256": _sha256(inputs_path),
                "checkpoint_count": len(index_rows),
            }
        )

    model_order = [model for model in MODELS if model in seen_models]
    if set(model_order) != seen_models:
        raise ValueError(f"Unknown models in shards: {sorted(seen_models.difference(MODELS))}")
    experiment = deepcopy(reference_shared)
    experiment["models"] = model_order
    experiment["layer_schedule"] = {
        model: combined_layers[model] for model in model_order
    }
    seeds = experiment["initialization_seeds"]
    expected = (
        len(model_order)
        * len(experiment["datasets"])
        * len(experiment["probe_types"])
        * len(TARGETS)
        * experiment["num_selected_layers"]
        * len(seeds)
    )
    key_fields = ("seed", "model", "dataset", "probe_type", "target", "layer")
    keys = {tuple(row[field] for field in key_fields) for row in combined_rows}
    if len(combined_rows) != expected or len(keys) != expected:
        raise ValueError(
            f"Expected {expected} unique checkpoints, found {len(combined_rows)} rows "
            f"and {len(keys)} keys."
        )
    if {int(row["split_seed"]) for row in combined_rows} != {experiment["fixed_split_seed"]}:
        raise ValueError("Merged checkpoints do not all share the configured split.")
    if any(int(row["seed"]) != int(row["init_seed"]) for row in combined_rows):
        raise ValueError("Merged seed aliases do not equal initialization seeds.")
    input_keys = {
        (row["model"], row["dataset"], row["kind"]) for row in combined_inputs
    }
    if len(input_keys) != len(combined_inputs):
        raise ValueError("Duplicate input fingerprints across shards.")

    combined_rows.sort(
        key=lambda row: (
            int(row["seed"]),
            model_order.index(row["model"]),
            row["dataset"],
            row["probe_type"],
            row["target"],
            int(row["layer"]),
        )
    )
    combined_inputs.sort(key=lambda row: (row["model"], row["dataset"], row["kind"]))
    index_output = output_run / "tables/checkpoint_index.csv"
    inputs_output = output_run / "tables/input_fingerprints.csv"
    _atomic_csv(index_output, INDEX_FIELDS, combined_rows)
    _atomic_csv(inputs_output, INPUT_FIELDS, combined_inputs)
    manifest = {
        "format_version": 2,
        "run_id": reference_run_id,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_count": expected,
        "experiment": experiment,
        "storage": "self-contained consolidated source; checkpoint files are hard-linked from verified training shards",
        "training_shard_provenance": sorted(records, key=lambda row: model_order.index(row["model"])),
        "checkpoint_index": str(index_output),
        "checkpoint_index_sha256": _sha256(index_output),
        "input_fingerprints": str(inputs_output),
        "input_fingerprints_sha256": _sha256(inputs_output),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }
    _atomic_json(output_run / "manifest.json", manifest)
    print(f"Merged {len(shards)} shards and {expected} checkpoints into {output_run}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    merge(arguments.shards, arguments.output_run, arguments.overwrite)
