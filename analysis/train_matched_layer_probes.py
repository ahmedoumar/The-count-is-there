"""Train gt/output probes at a fixed, shared set of transformer layers.

This is an isolated experimental driver. It reads the activation tensors and
train/test splits from existing ``scripts/probing_results_SEED_*`` directories,
but writes only beneath an explicit new run directory. No best-layer selection
is performed: every requested architecture, target, and layer is retained.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
# original (when this file lived in analysis_tmp/paper_analysis/): REPO_ROOT = SCRIPT_DIR.parents[1]
REPO_ROOT = SCRIPT_DIR.parents[0]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from model import (  # noqa: E402
    CircularProbe,
    MLP,
    MultiClassLogisticRegression,
    RidgeRegression,
)
from utils import seed_everything  # noqa: E402


MODELS = (
    "InternVL2-1B",
    "InternVL2-4B",
    "Qwen3-VL-2B-Instruct",
    "Qwen3-VL-8B-Instruct",
)
DATASETS = (
    "diff_col_diff_shape",
    "diff_col_sing_shape",
    "sing_col_diff_shape",
    "sing_col_sing_shape",
    "countbench",
)
PROBE_TYPES = ("linear", "mlp", "logistic", "circular")
TARGETS = ("gt_probe", "output_probe")
MODEL_BLOCK_COUNTS = {
    "InternVL2-1B": 24,
    "InternVL2-4B": 32,
    "Qwen3-VL-2B-Instruct": 28,
    "Qwen3-VL-8B-Instruct": 36,
}
RANKS = {"linear": 1, "circular": 2, "logistic": 8, "mlp": 8}
INDEX_FIELDS = (
    "run_id",
    "seed",
    "split_seed",
    "init_seed",
    "model",
    "dataset",
    "probe_type",
    "target",
    "layer",
    "relative_depth",
    "input_dim",
    "n_train",
    "n_test",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "majority_baseline",
    "final_train_loss",
    "epochs",
    "learning_rate",
    "optimizer",
    "checkpoint",
)
INPUT_FIELDS = (
    "seed",
    "model",
    "dataset",
    "kind",
    "path",
    "size_bytes",
    "mtime_ns",
    "sha256",
)

WORD_TO_INT = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def parse_response(response) -> int:
    if not isinstance(response, str):
        return 0
    match = re.search(r"\{(\d+)\}", response)
    if match:
        return int(match.group(1))
    numbers = re.findall(r"\d+", response)
    if numbers:
        return int(numbers[-1])
    lower = response.lower()
    for word, value in WORD_TO_INT.items():
        if re.search(rf"\b{word}\b", lower):
            return value
    return 0


def clamp_count(value: int) -> int:
    return max(1, min(9, int(value)))


def selected_layers(model: str, count: int = 8) -> list[int]:
    """Return fixed, evenly spaced post-block hidden-state indices."""
    if count < 1:
        raise ValueError("The number of selected layers must be positive.")
    block_count = MODEL_BLOCK_COUNTS[model]
    layers = np.rint(np.linspace(1, block_count, count)).astype(int).tolist()
    layers = list(dict.fromkeys(layers))
    if len(layers) != count:
        raise ValueError(f"Requested {count} unique layers for {model}, got {layers}.")
    return layers


def checkpoint_relative_path(
    seed: int, model: str, dataset: str, probe_type: str, target: str, layer: int
) -> Path:
    return (
        Path("checkpoints")
        / f"seed_{seed:03d}"
        / model
        / dataset
        / probe_type
        / target
        / f"layer_{layer:03d}.pt"
    )


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_provenance() -> dict:
    def git(*arguments: str) -> str:
        completed = subprocess.run(
            ("git", *arguments),
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    try:
        return {
            "revision": git("rev-parse", "HEAD"),
            "worktree_dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"revision": "unavailable", "worktree_dirty": None}


def _log(run_dir: Path, message: str) -> None:
    print(message)
    with (run_dir / "logs/training.log").open("a") as handle:
        handle.write(message + "\n")


def file_fingerprint(path: Path, mode: str) -> dict:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(path) if mode == "sha256" else "",
    }


def _append_csv(path: Path, fields: tuple[str, ...], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def _read_csv_keys(path: Path, fields: tuple[str, ...]) -> tuple[set[tuple], list[dict]]:
    if not path.exists():
        return set(), []
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = {tuple(row[field] for field in fields) for row in rows}
    return keys, rows


def experiment_config(args) -> dict:
    schedules = {model: selected_layers(model, args.num_layers) for model in args.models}
    fixed_split_seed = getattr(args, "fixed_split_seed", None)
    deterministic = bool(getattr(args, "deterministic", False))
    fixed_split = fixed_split_seed is not None
    return {
        "run_id": args.run_id,
        "seeds": list(args.seeds),
        "seed_semantics": "initialization_seed" if fixed_split else "split_and_initialization_seed",
        "initialization_seeds": list(args.seeds),
        "fixed_split_seed": fixed_split_seed,
        "models": list(args.models),
        "datasets": list(args.datasets),
        "probe_types": list(args.probe_types),
        "targets": list(TARGETS),
        "epochs": args.epochs,
        "num_selected_layers": args.num_layers,
        "layer_policy": "round(linspace(1, number_of_transformer_blocks, count))",
        "layer_index_convention": (
            "Index 0 is excluded; indices 1..L are post-transformer-block hidden states."
        ),
        "layer_schedule": schedules,
        "weight_subspace_ranks": RANKS,
        "training_recipe": {
            "linear": {"optimizer": "Adam", "learning_rate": 0.01, "ridge_lambda": 0.1},
            "mlp": {
                "optimizer": "Adam",
                "learning_rate": 0.001,
                "hidden_dim": 512,
                "output_dim": 9,
            },
            "logistic": {"optimizer": "Adam", "learning_rate": 0.001, "classes": 9},
            "circular": {
                "optimizer": "AdamW",
                "learning_rate": 0.001,
                "basis": 10,
                "loss": "SmoothL1(beta=1.0)",
            },
        },
        "selection": "none; every prescribed layer and both targets are retained",
        "input_root": str(args.input_root.resolve()),
        "input_fingerprint_mode": args.fingerprint,
        "deterministic_algorithms": deterministic,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def initialize_run(args) -> tuple[Path, dict]:
    run_dir = args.run_dir.resolve()
    manifest_path = run_dir / "manifest.json"
    config = experiment_config(args)
    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.resume:
            raise FileExistsError(
                f"Run directory is not empty: {run_dir}. Use --resume only for this exact run."
            )
        if not manifest_path.is_file():
            raise RuntimeError(f"Cannot resume without manifest: {manifest_path}")
        existing = json.loads(manifest_path.read_text())
        if existing.get("experiment") != config:
            raise RuntimeError("Existing manifest does not match the requested experiment.")
        return run_dir, existing

    run_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("checkpoints", "tables", "figures/synthetic", "figures/countbench", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "git": _git_provenance(),
        "source_sha256": _sha256(Path(__file__)),
        "software": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__},
        "experiment": config,
    }
    _atomic_json(manifest_path, manifest)
    return run_dir, manifest


def _load_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty JSON list: {path}")
    return rows


def _targets(rows: list[dict], device: str) -> dict[str, torch.Tensor]:
    gt = torch.tensor([int(row["count"]) for row in rows], dtype=torch.long, device=device)
    output = torch.tensor(
        [clamp_count(parse_response(row.get("model_response", ""))) for row in rows],
        dtype=torch.long,
        device=device,
    )
    return {"gt_probe": gt, "output_probe": output}


def _layer_matrix(activations: dict, rows: list[dict], layer: int, device: str) -> torch.Tensor:
    missing = [row["id"] for row in rows if row["id"] not in activations]
    if missing:
        raise KeyError(f"{len(missing)} split IDs lack activations; first={missing[0]!r}")
    matrix = torch.stack(
        [activations[row["id"]][layer].reshape(-1).float() for row in rows], dim=0
    )
    return matrix.to(device)


def _training_spec(probe_type: str) -> tuple[float, str]:
    if probe_type == "linear":
        return 0.01, "Adam"
    if probe_type == "circular":
        return 0.001, "AdamW"
    return 0.001, "Adam"


def train_probe(
    probe_type: str,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    seed: int,
) -> tuple[torch.nn.Module, float]:
    """Train one probe with the unchanged full-batch recipe."""
    seed_everything(seed)
    input_dim = x_train.shape[1]
    learning_rate, optimizer_name = _training_spec(probe_type)

    if probe_type == "linear":
        probe = RidgeRegression(input_dim, lambda_=0.1).to(x_train.device)
        optimizer = torch.optim.Adam(probe.parameters(), lr=learning_rate)

        def loss_fn():
            return probe.loss(x_train, y_train.float())

    elif probe_type == "mlp":
        probe = MLP(input_dim, 512, 9).to(x_train.device)
        optimizer = torch.optim.Adam(probe.parameters(), lr=learning_rate)
        criterion = torch.nn.CrossEntropyLoss()

        def loss_fn():
            return criterion(probe(x_train), y_train - 1)

    elif probe_type == "logistic":
        probe = MultiClassLogisticRegression(input_dim, 9).to(x_train.device)
        optimizer = torch.optim.Adam(probe.parameters(), lr=learning_rate)
        criterion = torch.nn.CrossEntropyLoss()

        def loss_fn():
            return criterion(probe(x_train), y_train - 1)

    elif probe_type == "circular":
        probe = CircularProbe(input_dim, basis=10, bias=False).to(x_train.device)
        optimizer = torch.optim.AdamW(probe.parameters(), lr=learning_rate)
        criterion = torch.nn.SmoothL1Loss(beta=1.0)

        def loss_fn():
            return criterion(probe.forward_digit(x_train), y_train.float())

    else:
        raise ValueError(f"Unsupported probe type: {probe_type}")

    probe.train()
    loss = None
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        optimizer.step()
    if loss is None or not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite final loss for {probe_type}: {loss}")
    return probe, float(loss.detach().cpu())


def predict(probe_type: str, probe: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    probe.eval()
    with torch.no_grad():
        if probe_type == "linear":
            return probe(x).long()
        if probe_type == "circular":
            return torch.round(probe.forward_digit(x)).long() % 10
        return torch.argmax(probe(x), dim=1) + 1


def evaluate(probe_type: str, probe: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    predictions = predict(probe_type, probe, x)
    y_cpu = y.detach().cpu().numpy()
    predictions_cpu = predictions.detach().cpu().numpy()
    precision_values = []
    recall_values = []
    f1_values = []
    for label in np.union1d(y_cpu, predictions_cpu):
        true_positive = np.sum((y_cpu == label) & (predictions_cpu == label))
        false_positive = np.sum((y_cpu != label) & (predictions_cpu == label))
        false_negative = np.sum((y_cpu == label) & (predictions_cpu != label))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
    majority = max(Counter(y_cpu.tolist()).values()) / len(y_cpu)
    return {
        "accuracy": float(np.mean(predictions_cpu == y_cpu)),
        "precision": float(np.mean(precision_values)),
        "recall": float(np.mean(recall_values)),
        "f1": float(np.mean(f1_values)),
        "majority_baseline": float(majority),
    }


def _cpu_state_dict(probe: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in probe.state_dict().items()}


def _checkpoint_key(row: dict) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in ("seed", "model", "dataset", "probe_type", "target", "layer"))


def _record_inputs(
    run_dir: Path,
    seed: int,
    model: str,
    dataset: str,
    paths: dict[str, Path],
    mode: str,
    known_keys: set[tuple],
) -> None:
    table = run_dir / "tables/input_fingerprints.csv"
    for kind, path in paths.items():
        key = (str(seed), model, dataset, kind)
        if key in known_keys:
            continue
        fingerprint = file_fingerprint(path, mode)
        row = {"seed": seed, "model": model, "dataset": dataset, "kind": kind, **fingerprint}
        _append_csv(table, INPUT_FIELDS, row)
        known_keys.add(key)


def run(args) -> None:
    deterministic = bool(getattr(args, "deterministic", False))
    fixed_split_seed = getattr(args, "fixed_split_seed", None)
    if deterministic:
        torch.use_deterministic_algorithms(True)
    run_dir, manifest = initialize_run(args)
    index_path = run_dir / "tables/checkpoint_index.csv"
    index_key_fields = ("seed", "model", "dataset", "probe_type", "target", "layer")
    existing_keys, existing_rows = _read_csv_keys(index_path, index_key_fields)
    input_keys, _ = _read_csv_keys(
        run_dir / "tables/input_fingerprints.csv", ("seed", "model", "dataset", "kind")
    )
    expected = (
        len(args.seeds)
        * len(args.models)
        * len(args.datasets)
        * len(args.probe_types)
        * len(TARGETS)
        * args.num_layers
    )
    _log(run_dir, f"Run directory: {run_dir}")
    _log(run_dir, f"Expected checkpoints: {expected}; already indexed: {len(existing_rows)}")

    for seed in args.seeds:
        split_seed = fixed_split_seed if fixed_split_seed is not None else seed
        seed_dir = args.input_root / f"probing_results_SEED_{split_seed}"
        if not seed_dir.is_dir():
            raise FileNotFoundError(f"Missing seed input directory: {seed_dir}")
        for model in args.models:
            layers = selected_layers(model, args.num_layers)
            for dataset in args.datasets:
                paths = {
                    "activations": seed_dir / f"{model}_{dataset}_hidden_states.pt",
                    "train_split": seed_dir / f"training_samples_{dataset}_{model}.json",
                    "test_split": seed_dir / f"testing_samples_{dataset}_{model}.json",
                }
                for path in paths.values():
                    if not path.is_file():
                        raise FileNotFoundError(path)
                _record_inputs(
                    run_dir, split_seed, model, dataset, paths, args.fingerprint, input_keys
                )

                _log(
                    run_dir,
                    f"Loading split_seed={split_seed} init_seed={seed} "
                    f"model={model} dataset={dataset}",
                )
                activations = torch.load(paths["activations"], map_location="cpu", weights_only=False)
                train_rows = _load_rows(paths["train_split"])
                test_rows = _load_rows(paths["test_split"])
                first_value = next(iter(activations.values()))
                expected_states = MODEL_BLOCK_COUNTS[model] + 1
                if len(first_value) != expected_states:
                    raise ValueError(
                        f"{model} expected {expected_states} hidden states, found {len(first_value)}."
                    )
                train_targets = _targets(train_rows, args.device)
                test_targets = _targets(test_rows, args.device)

                for layer in layers:
                    x_train = _layer_matrix(activations, train_rows, layer, args.device)
                    x_test = _layer_matrix(activations, test_rows, layer, args.device)
                    for probe_type in args.probe_types:
                        learning_rate, optimizer_name = _training_spec(probe_type)
                        for target in TARGETS:
                            key = (str(seed), model, dataset, probe_type, target, str(layer))
                            relative_path = checkpoint_relative_path(
                                seed, model, dataset, probe_type, target, layer
                            )
                            checkpoint_path = run_dir / relative_path
                            if key in existing_keys:
                                if not checkpoint_path.is_file():
                                    raise RuntimeError(
                                        f"Index references a missing checkpoint: {checkpoint_path}"
                                    )
                                continue
                            if checkpoint_path.exists():
                                raise RuntimeError(
                                    f"Unindexed checkpoint would be overwritten: {checkpoint_path}"
                                )

                            probe, final_loss = train_probe(
                                probe_type,
                                x_train,
                                train_targets[target],
                                args.epochs,
                                seed,
                            )
                            metrics = evaluate(
                                probe_type, probe, x_test, test_targets[target]
                            )
                            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                            temporary = checkpoint_path.with_suffix(".pt.tmp")
                            payload = {
                                "format_version": 1,
                                "run_id": args.run_id,
                                "seed": seed,
                                "split_seed": split_seed,
                                "init_seed": seed,
                                "model": model,
                                "dataset": dataset,
                                "probe_type": probe_type,
                                "target": target,
                                "layer": layer,
                                "relative_depth": layer / MODEL_BLOCK_COUNTS[model],
                                "input_dim": int(x_train.shape[1]),
                                "state_dict": _cpu_state_dict(probe),
                                "training": {
                                    "epochs": args.epochs,
                                    "learning_rate": learning_rate,
                                    "optimizer": optimizer_name,
                                    "seed": seed,
                                    "split_seed": split_seed,
                                    "init_seed": seed,
                                },
                                "metrics": metrics,
                                "final_train_loss": final_loss,
                            }
                            torch.save(payload, temporary)
                            os.replace(temporary, checkpoint_path)
                            row = {
                                "run_id": args.run_id,
                                "seed": seed,
                                "split_seed": split_seed,
                                "init_seed": seed,
                                "model": model,
                                "dataset": dataset,
                                "probe_type": probe_type,
                                "target": target,
                                "layer": layer,
                                "relative_depth": layer / MODEL_BLOCK_COUNTS[model],
                                "input_dim": int(x_train.shape[1]),
                                "n_train": len(train_rows),
                                "n_test": len(test_rows),
                                **metrics,
                                "final_train_loss": final_loss,
                                "epochs": args.epochs,
                                "learning_rate": learning_rate,
                                "optimizer": optimizer_name,
                                "checkpoint": str(relative_path),
                            }
                            _append_csv(index_path, INDEX_FIELDS, row)
                            existing_keys.add(key)
                            _log(
                                run_dir,
                                f"  layer={layer:02d} {probe_type:8s} {target:12s} "
                                f"acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f}"
                            )
                            del probe
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                    del x_train, x_test
                del activations, train_targets, test_targets

    final_keys, final_rows = _read_csv_keys(index_path, index_key_fields)
    if len(final_rows) != expected or len(final_keys) != expected:
        raise RuntimeError(
            f"Expected {expected} unique checkpoints, found {len(final_rows)} rows and "
            f"{len(final_keys)} unique keys."
        )
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["checkpoint_count"] = expected
    _atomic_json(run_dir / "manifest.json", manifest)
    _log(run_dir, f"Completed {expected} checkpoints in {run_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="matched_layer_weight_svcca_8layers_v1")
    parser.add_argument("--input-root", type=Path, default=REPO_ROOT / "scripts")
    parser.add_argument("--seeds", type=int, nargs="+", default=(6, 24, 42))
    parser.add_argument(
        "--fixed-split-seed",
        type=int,
        help="Read one fixed split for every seed; --seeds then controls initialization only.",
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--probe-types", nargs="+", choices=PROBE_TYPES, default=PROBE_TYPES)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fingerprint", choices=("sha256", "stat"), default="sha256")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Require deterministic PyTorch operations (set CUBLAS_WORKSPACE_CONFIG for CUDA).",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
