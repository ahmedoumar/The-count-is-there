#!/usr/bin/env python3
"""Run a full-test causal steering evaluation on saved counting test samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

_SCRIPT_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _SCRIPT_DIR.parent
_SELF_CORRECTION_DIR = _SCRIPTS_DIR / "self_correction"
for _path in (str(_SCRIPTS_DIR), str(_SELF_CORRECTION_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from counting_vlm_backend import (  # noqa: E402
    _extract_hidden_tensor,
    detect_model_family,
    load_internvl_model_and_tokenizer,
    normalize_model_tag,
    resolve_counting_image_path,
    resolve_transformer_layers,
    run_internvl_chat,
)

try:
    from self_correction_counting import parse_response  # noqa: E402
except Exception:  # pragma: no cover
    _WORD_TO_INT = {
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

    def parse_response(response):
        if not isinstance(response, str):
            return 0
        match = re.search(r"\{(\d+)\}", response)
        if match:
            return int(match.group(1))
        numbers = re.findall(r"\d+", response)
        if numbers:
            return int(numbers[-1])
        lower = response.lower()
        for word, val in _WORD_TO_INT.items():
            if re.search(rf"\b{word}\b", lower):
                return val
        return 0


DEFAULT_MODEL_ID = "OpenGVLab/InternVL2-1B"
DEFAULT_DATASET_NAME = "sing_col_sing_shape"
DEFAULT_QUESTION = "How many object(s) are in this image?"
OUTPUT_FORMAT_INSTRUCTION = "Output only the final count in the format {count}."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full-test causal steering on saved counting test samples."
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="HuggingFace model id. Only InternVL models are supported.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=DEFAULT_DATASET_NAME,
        help="Dataset name used to locate saved artifacts and data.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used to select the saved results directory.",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="",
        help="Directory with saved test split and best probe artifacts.",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0],
        help="Steering strengths to evaluate.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap on the number of test samples to rerun.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Generation budget for each rerun.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help=(
            "Directory to save causal intervention summaries, detailed rows, "
            "and plots. Defaults to <results_dir>/causal_intervention."
        ),
    )
    return parser.parse_args()


def build_query(question: str | None) -> str:
    prompt = (question or DEFAULT_QUESTION).strip()
    prompt = re.sub(r"\s*Answer:\s*$", "", prompt, flags=re.IGNORECASE)
    if OUTPUT_FORMAT_INSTRUCTION.lower() not in prompt.lower():
        prompt = f"{prompt} {OUTPUT_FORMAT_INSTRUCTION}".strip()
    return f"<image>\n{prompt}"


def rms(hidden: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(hidden, dim=-1) / math.sqrt(hidden.shape[-1])


def load_best_logistic_probe(
    results_dir: Path, dataset_name: str, model_tag: str
) -> tuple[torch.nn.Module, int, torch.Tensor]:
    matches = sorted(
        results_dir.glob(f"logistic_{dataset_name}_{model_tag}_gt_probe_best_layer_*.pt")
    )
    if not matches:
        raise FileNotFoundError(
            f"No saved best logistic gt_probe found in {results_dir} for "
            f"dataset={dataset_name!r}, model={model_tag!r}."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Expected exactly one saved best logistic gt_probe, found {len(matches)}: "
            f"{[match.name for match in matches]}"
        )

    probe_path = matches[0]
    layer_match = re.search(r"_best_layer_(\d+)\.pt$", probe_path.name)
    if layer_match is None:
        raise RuntimeError(f"Unable to parse best layer from filename: {probe_path.name}")

    best_layer = int(layer_match.group(1))
    probe = torch.load(probe_path, map_location="cpu", weights_only=False)
    state_dict = probe.state_dict()
    if "linear.weight" not in state_dict:
        raise RuntimeError(
            f"Saved probe at {probe_path} does not look like logistic regression."
        )
    weight = state_dict["linear.weight"].detach().cpu().float()
    return probe, best_layer, weight


def load_testing_samples(
    results_dir: Path, dataset_name: str, model_tag: str
) -> list[dict]:
    samples_path = results_dir / f"testing_samples_{dataset_name}_{model_tag}.json"
    if not samples_path.exists():
        raise FileNotFoundError(f"Testing samples file not found: {samples_path}")
    with samples_path.open("r") as handle:
        return json.load(handle)


def normalize_vector(vector: torch.Tensor) -> torch.Tensor:
    vector = vector.detach().cpu().float().view(-1)
    norm = torch.linalg.vector_norm(vector)
    if not torch.isfinite(norm) or norm.item() == 0.0:
        raise ValueError("Cannot normalize a zero or non-finite vector.")
    return vector / norm


def make_direction_vector(
    weight: torch.Tensor, true_count: int, wrong_count: int
) -> torch.Tensor:
    return normalize_vector(weight[true_count - 1] - weight[wrong_count - 1])


def select_direction_vector(
    weight: torch.Tensor, true_count: int, baseline_count: int
) -> tuple[torch.Tensor, str]:
    if 1 <= baseline_count <= 9 and baseline_count != true_count:
        return make_direction_vector(weight, true_count, baseline_count), "pairwise_from_baseline"
    return normalize_vector(weight[true_count - 1]), "true_class_weight"


def make_random_direction(
    hidden_dim: int, base_seed: int, sample_id: str, alpha: float
) -> torch.Tensor:
    seed_key = f"{base_seed}:{sample_id}:{alpha}:random_control"
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return normalize_vector(torch.randn(hidden_dim, generator=generator))


def make_intervention_hook(direction: torch.Tensor, alpha: float):
    state = {"applied": False}

    def hook_fn(_module, _inputs, output):
        hidden = _extract_hidden_tensor(output)
        if hidden is None or hidden.size(1) <= 1 or state["applied"]:
            return output

        last_token = hidden[:, -1, :]
        direction_local = direction.to(device=last_token.device, dtype=last_token.dtype)
        scale = rms(last_token).to(dtype=last_token.dtype).unsqueeze(-1)

        hidden_mod = hidden.clone()
        hidden_mod[:, -1, :] = last_token + alpha * scale * direction_local.unsqueeze(0)
        state["applied"] = True

        if isinstance(output, tuple):
            return (hidden_mod,) + tuple(output[1:])
        return hidden_mod

    return hook_fn, state


def run_single_case(
    model,
    tokenizer,
    layer_module,
    image_path: str,
    query: str,
    max_new_tokens: int,
    direction: torch.Tensor | None = None,
    alpha: float | None = None,
) -> tuple[str, int, bool]:
    handle = None
    state = {"applied": False}
    if direction is not None:
        hook_fn, state = make_intervention_hook(direction, float(alpha))
        handle = layer_module.register_forward_hook(hook_fn)

    try:
        response = run_internvl_chat(
            model=model,
            tokenizer=tokenizer,
            image_path=image_path,
            query=query,
            max_new_tokens=max_new_tokens,
        )
    finally:
        if handle is not None:
            handle.remove()

    return response, int(parse_response(response)), bool(state["applied"])


def summarize_results(rows: list[dict], *, num_loaded: int, num_skipped: int) -> dict:
    baseline_by_sample = {
        row["sample_id"]: bool(row["baseline_correct"])
        for row in rows
    }
    num_evaluated = len(baseline_by_sample)
    baseline_correct = sum(int(is_correct) for is_correct in baseline_by_sample.values())
    baseline_accuracy = (baseline_correct / num_evaluated) if num_evaluated else 0.0
    grouped: dict[float, dict[str, float]] = {}
    for row in rows:
        bucket = grouped.setdefault(
            row["alpha"],
            {
                "num_evaluated": 0,
                "baseline_correct": 0,
                "steered_correct": 0,
                "random_correct": 0,
                "steered_wrong_to_correct": 0,
                "steered_correct_to_wrong": 0,
                "random_wrong_to_correct": 0,
                "random_correct_to_wrong": 0,
                "steered_hook_applied": 0,
                "random_hook_applied": 0,
                "pairwise_from_baseline_count": 0,
                "true_class_weight_count": 0,
            },
        )
        bucket["num_evaluated"] += 1
        bucket["baseline_correct"] += int(row["baseline_correct"])
        bucket["steered_correct"] += int(row["steered_correct"])
        bucket["random_correct"] += int(row["random_correct"])
        bucket["steered_wrong_to_correct"] += int(
            (not row["baseline_correct"]) and row["steered_correct"]
        )
        bucket["steered_correct_to_wrong"] += int(
            row["baseline_correct"] and (not row["steered_correct"])
        )
        bucket["random_wrong_to_correct"] += int(
            (not row["baseline_correct"]) and row["random_correct"]
        )
        bucket["random_correct_to_wrong"] += int(
            row["baseline_correct"] and (not row["random_correct"])
        )
        bucket["steered_hook_applied"] += int(row["steered_hook_applied"])
        bucket["random_hook_applied"] += int(row["random_hook_applied"])
        bucket[f'{row["steering_mode"]}_count'] += 1

    results_by_alpha = []
    for alpha in sorted(grouped):
        bucket = grouped[alpha]
        total = bucket["num_evaluated"]
        steered_rate = bucket["steered_correct"] / total if total else 0.0
        random_rate = bucket["random_correct"] / total if total else 0.0
        results_by_alpha.append(
            {
                "alpha": alpha,
                "num_evaluated": total,
                "baseline_correct": bucket["baseline_correct"],
                "steered_correct": bucket["steered_correct"],
                "random_correct": bucket["random_correct"],
                "baseline_accuracy": baseline_accuracy,
                "steered_accuracy": steered_rate,
                "random_accuracy": random_rate,
                "steered_accuracy_delta": steered_rate - baseline_accuracy,
                "random_accuracy_delta": random_rate - baseline_accuracy,
                "steered_wrong_to_correct": bucket["steered_wrong_to_correct"],
                "steered_correct_to_wrong": bucket["steered_correct_to_wrong"],
                "random_wrong_to_correct": bucket["random_wrong_to_correct"],
                "random_correct_to_wrong": bucket["random_correct_to_wrong"],
                "steered_hook_applied": bucket["steered_hook_applied"],
                "random_hook_applied": bucket["random_hook_applied"],
                "pairwise_from_baseline_count": bucket["pairwise_from_baseline_count"],
                "true_class_weight_count": bucket["true_class_weight_count"],
            }
        )
    return {
        "num_test_samples_loaded": num_loaded,
        "num_samples_evaluated": num_evaluated,
        "num_samples_skipped": num_skipped,
        "baseline_correct": baseline_correct,
        "baseline_accuracy": baseline_accuracy,
        "results_by_alpha": results_by_alpha,
    }


def build_output_paths(
    output_dir: Path,
    *,
    dataset_name: str,
    model_tag: str,
    seed: int,
    best_layer: int,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"causal_intervention_counting_{dataset_name}_{model_tag}_"
        f"seed_{seed}_layer_{best_layer}"
    )
    return {
        "summary_json": output_dir / f"{stem}_summary.json",
        "rows_json": output_dir / f"{stem}_rows.json",
        "accuracy_plot": output_dir / f"{stem}_accuracy_vs_alpha.png",
        "transition_plot": output_dir / f"{stem}_transitions_vs_alpha.png",
    }


def save_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def save_plots(summary: dict, output_paths: dict[str, Path]) -> dict[str, str]:
    rows = summary.get("results_by_alpha", [])
    if not rows:
        return {}

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    alphas = [row["alpha"] for row in rows]
    baseline_accuracy = float(summary["baseline_accuracy"])

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(
        alphas,
        [row["steered_accuracy"] for row in rows],
        marker="o",
        linewidth=2,
        color="tab:blue",
        label="Steered",
    )
    ax.plot(
        alphas,
        [row["random_accuracy"] for row in rows],
        marker="s",
        linewidth=2,
        color="tab:orange",
        label="Random control",
    )
    ax.axhline(
        baseline_accuracy,
        linestyle="--",
        linewidth=1.5,
        color="black",
        label=f"Baseline (no steering): {baseline_accuracy:.1%}",
    )
    ax.set_title("Causal Steering Accuracy vs. Alpha")
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_paths["accuracy_plot"], dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(
        alphas,
        [row["steered_wrong_to_correct"] for row in rows],
        marker="o",
        linewidth=2,
        color="tab:green",
        label="Steered wrong->correct",
    )
    ax.plot(
        alphas,
        [row["steered_correct_to_wrong"] for row in rows],
        marker="o",
        linewidth=2,
        color="tab:red",
        label="Steered correct->wrong",
    )
    ax.plot(
        alphas,
        [row["random_wrong_to_correct"] for row in rows],
        marker="s",
        linewidth=2,
        color="tab:olive",
        label="Random wrong->correct",
    )
    ax.plot(
        alphas,
        [row["random_correct_to_wrong"] for row in rows],
        marker="s",
        linewidth=2,
        color="tab:brown",
        label="Random correct->wrong",
    )
    ax.set_title("Prediction Transitions vs. Alpha")
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Samples")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_paths["transition_plot"], dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "accuracy_plot": str(output_paths["accuracy_plot"]),
        "transition_plot": str(output_paths["transition_plot"]),
    }


def save_artifacts(summary: dict, rows: list[dict], output_paths: dict[str, Path]) -> dict:
    artifact_paths = {
        "summary_json": str(output_paths["summary_json"]),
        "rows_json": str(output_paths["rows_json"]),
    }
    save_json(output_paths["rows_json"], rows)
    artifact_paths.update(save_plots(summary, output_paths))
    summary["artifact_paths"] = artifact_paths
    save_json(output_paths["summary_json"], summary)
    return summary


def print_summary(summary: dict) -> None:
    print("\n=== Full-Test Causal Steering Summary ===")
    print(f"Dataset: {summary['dataset_name']}")
    print(f"Model: {summary['model_id']}")
    print(f"Seed: {summary['seed']}")
    print(f"Best logistic gt_probe layer: {summary['best_layer']}")
    print(f"Loaded test samples: {summary['num_test_samples_loaded']}")
    print(f"Evaluated samples: {summary['num_samples_evaluated']}")
    print(f"Skipped samples: {summary['num_samples_skipped']}")
    print(
        "Baseline accuracy: "
        f"{summary['baseline_correct']}/{summary['num_samples_evaluated']} "
        f"({summary['baseline_accuracy'] * 100.0:.2f}%)"
    )

    artifact_paths = summary.get("artifact_paths", {})

    if not summary["results_by_alpha"]:
        print("No per-alpha results available.")
        if artifact_paths:
            print("\nSaved artifacts:")
            for name, path in artifact_paths.items():
                print(f"  {name}: {path}")
        return

    for row in summary["results_by_alpha"]:
        print(f"\nAlpha = {row['alpha']}")
        print(
            f"  Steered accuracy: {row['steered_correct']}/{row['num_evaluated']} "
            f"({row['steered_accuracy'] * 100.0:.2f}%, "
            f"delta {row['steered_accuracy_delta'] * 100.0:+.2f} pts)"
        )
        print(
            f"  Random accuracy: {row['random_correct']}/{row['num_evaluated']} "
            f"({row['random_accuracy'] * 100.0:.2f}%, "
            f"delta {row['random_accuracy_delta'] * 100.0:+.2f} pts)"
        )
        print(
            "  Steered transitions: "
            f"wrong->correct={row['steered_wrong_to_correct']}, "
            f"correct->wrong={row['steered_correct_to_wrong']}"
        )
        print(
            "  Random transitions: "
            f"wrong->correct={row['random_wrong_to_correct']}, "
            f"correct->wrong={row['random_correct_to_wrong']}"
        )
        print(
            "  Steering modes: "
            f"pairwise_from_baseline={row['pairwise_from_baseline_count']}, "
            f"true_class_weight={row['true_class_weight_count']}"
        )
        print(
            "  Hook applied: "
            f"steered={row['steered_hook_applied']}, "
            f"random={row['random_hook_applied']}"
        )

    if artifact_paths:
        print("\nSaved artifacts:")
        for name, path in artifact_paths.items():
            print(f"  {name}: {path}")


def main() -> None:
    args = parse_args()

    if detect_model_family(args.model_id) != "internvl":
        raise ValueError(
            f"Only InternVL models are supported by this script. Got {args.model_id!r}."
        )

    model_tag = normalize_model_tag(args.model_id)
    results_dir = Path(args.results_dir) if args.results_dir else Path(
        f"scripts/probing_results_SEED_{args.seed}"
    )
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "causal_intervention"
    data_dir = str(_SCRIPTS_DIR / "data" / args.dataset_name)

    print(f"Using results dir: {results_dir}")
    print(f"Using output dir: {output_dir}")
    print(f"Using data dir: {data_dir}")

    _, best_layer, weight = load_best_logistic_probe(results_dir, args.dataset_name, model_tag)
    output_paths = build_output_paths(
        output_dir,
        dataset_name=args.dataset_name,
        model_tag=model_tag,
        seed=args.seed,
        best_layer=best_layer,
    )
    testing_samples = load_testing_samples(results_dir, args.dataset_name, model_tag)
    selected_samples = testing_samples

    if args.max_samples is not None:
        selected_samples = selected_samples[: max(args.max_samples, 0)]

    print(f"Loaded {len(testing_samples)} saved test samples.")
    print(f"Selected {len(selected_samples)} test samples for rerun.")
    print(f"Best logistic gt_probe layer: {best_layer}")

    if not selected_samples:
        summary = {
            "seed": args.seed,
            "model_id": args.model_id,
            "dataset_name": args.dataset_name,
            "best_layer": best_layer,
            "num_test_samples_loaded": len(testing_samples),
            "num_samples_evaluated": 0,
            "num_samples_skipped": 0,
            "baseline_correct": 0,
            "baseline_accuracy": 0.0,
            "results_by_alpha": [],
        }
        save_artifacts(summary, [], output_paths)
        print_summary(summary)
        return

    print(f"Loading model: {args.model_id}")
    model, tokenizer = load_internvl_model_and_tokenizer(args.model_id)
    layers = resolve_transformer_layers(model)
    if layers is None:
        raise RuntimeError("Unable to resolve transformer layers for InternVL model.")
    if best_layer < 0 or best_layer >= len(layers):
        raise IndexError(
            f"Best layer {best_layer} is out of range for model with {len(layers)} layers."
        )
    target_layer = layers[best_layer]

    rows = []
    skipped_samples = 0
    for item in tqdm(selected_samples, desc="Full-test causal steering"):
        image_path = resolve_counting_image_path(item, data_dir)
        if image_path is None:
            skipped_samples += 1
            print(f"[WARN] Skipping sample {item.get('id')} because the image path could not be resolved.")
            continue

        query = build_query(item.get("question"))
        true_count = int(item["count"])
        baseline_response, baseline_count, _ = run_single_case(
            model=model,
            tokenizer=tokenizer,
            layer_module=target_layer,
            image_path=image_path,
            query=query,
            max_new_tokens=args.max_new_tokens,
        )
        baseline_correct = bool(baseline_count == true_count)
        direction, steering_mode = select_direction_vector(weight, true_count, baseline_count)
        saved_model_response = item.get("model_response")
        saved_model_count = int(parse_response(saved_model_response))

        for alpha in args.alphas:
            random_direction = make_random_direction(
                hidden_dim=weight.shape[1],
                base_seed=args.seed,
                sample_id=str(item["id"]),
                alpha=float(alpha),
            )

            steered_response, steered_count, steered_hook_applied = run_single_case(
                model=model,
                tokenizer=tokenizer,
                layer_module=target_layer,
                image_path=image_path,
                query=query,
                max_new_tokens=args.max_new_tokens,
                direction=direction,
                alpha=alpha,
            )
            random_response, random_count, random_hook_applied = run_single_case(
                model=model,
                tokenizer=tokenizer,
                layer_module=target_layer,
                image_path=image_path,
                query=query,
                max_new_tokens=args.max_new_tokens,
                direction=random_direction,
                alpha=alpha,
            )

            rows.append(
                {
                    "seed": args.seed,
                    "sample_id": item["id"],
                    "image_path": image_path,
                    "question": item.get("question"),
                    "true_count": true_count,
                    "best_layer": best_layer,
                    "alpha": float(alpha),
                    "baseline_response": baseline_response,
                    "baseline_count": baseline_count,
                    "baseline_correct": baseline_correct,
                    "steering_mode": steering_mode,
                    "steered_response": steered_response,
                    "steered_count": steered_count,
                    "random_response": random_response,
                    "random_count": random_count,
                    "saved_model_response": saved_model_response,
                    "saved_model_count": saved_model_count,
                    "steered_correct": bool(steered_count == true_count),
                    "random_correct": bool(random_count == true_count),
                    "steered_hook_applied": bool(steered_hook_applied),
                    "random_hook_applied": bool(random_hook_applied),
                }
            )

    summary = {
        "seed": args.seed,
        "model_id": args.model_id,
        "dataset_name": args.dataset_name,
        "best_layer": best_layer,
    }
    summary.update(
        summarize_results(
            rows,
            num_loaded=len(testing_samples),
            num_skipped=skipped_samples,
        )
    )
    save_artifacts(summary, rows, output_paths)
    print_summary(summary)


if __name__ == "__main__":
    main()
