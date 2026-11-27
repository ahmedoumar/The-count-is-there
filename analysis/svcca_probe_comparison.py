"""
Probe weight-subspace comparison: gt_probe vs output_probe
===========================================================
Measures alignment between the weight row spaces of ``gt_probe`` (supervised on
ground-truth counts) and ``output_probe`` (supervised on model answers).

Weight-subspace pipeline per probe type, seed, model, and dataset:
  1. Extract weight matrices W_gt and W_out from trained probe checkpoints.
  2. Remove the common-class shift from multinomial-logistic weights.
  3. Retain up to k numerically nonzero right singular vectors.
  4. Report the mean cosine of the principal angles between those bases.

This weight metric is not statistical CCA or activation SVCCA. The historical
``weight_svcca`` CSV field is retained for compatibility. The optional
activation-projection calculation remains a separate metric.

Usage:
    python analysis/svcca_probe_comparison.py --results_dir scripts/probing_results_SEED_42
    python analysis/svcca_probe_comparison.py --results_dir scripts/probing_results_SEED_42 --probe_type logistic
    python analysis/svcca_probe_comparison.py --all_seeds
"""

import argparse
import csv
import json
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from dataset_config import (
    DATASET_LABELS as SHARED_DATASET_LABELS,
    DEFAULT_ANALYSIS_DATASETS,
    SUPPORTED_DATASETS,
    dataset_regex_fragment,
    discover_seed_result_dirs,
    resolve_datasets,
)

# ── path setup ───────────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
# original (when this file lived in analysis/):
# _REPO_ROOT = _SCRIPT_DIR.parents[1]
# _PKG_DIR = _REPO_ROOT / "arithmetic-error-probing"
_REPO_ROOT = _SCRIPT_DIR.parents[0]
_PKG_DIR = _REPO_ROOT / "scripts"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_ANALYSIS_DIR = _SCRIPT_DIR
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

# ── constants ─────────────────────────────────────────────────────────────────
PROBE_TYPES = ("linear", "mlp", "logistic", "circular")
PROBE_LABELS = {
    "linear": "Lin",
    "logistic": "Log",
    "mlp": "MLP",
    "circular": "Circ",
}
DATASET_LABELS = dict(SHARED_DATASET_LABELS)


def _probe_label(name: str) -> str:
    return PROBE_LABELS.get(name, name)


def _dataset_label(name: str) -> str:
    return DATASET_LABELS.get(name, name)


# ── weight extraction ─────────────────────────────────────────────────────────

def extract_weight_matrix(probe) -> np.ndarray:
    """Return a 2-D weight matrix [out_dim, in_dim] from any probe type.

    Strategy per probe class:
      RidgeRegression     → w unsqueezed to [1, d]
      MultiClassLogistic  → linear.weight  [num_classes, d]
      MLP                 → fc1.weight     [hidden, d]   (first projection; most informative)
      CircularProbe       → weights.weight [2, d]
    """
    sd = probe.state_dict()
    cls = type(probe).__name__

    if cls == "RidgeRegression":
        w = sd["w"].cpu().float().numpy()          # [d]
        return w[np.newaxis, :]                    # [1, d]

    if cls == "MultiClassLogisticRegression":
        return sd["linear.weight"].cpu().float().numpy()   # [9, d]

    if cls == "MLP":
        return sd["fc1.weight"].cpu().float().numpy()      # [hidden, d]

    if cls == "CircularProbe":
        return sd["weights.weight"].cpu().float().numpy()  # [2, d]

    # Fallback: gather all parameter tensors and stack rows
    rows = []
    for v in sd.values():
        if v.dim() == 1:
            rows.append(v.cpu().float().numpy()[np.newaxis, :])
        elif v.dim() == 2:
            rows.append(v.cpu().float().numpy())
    if rows:
        return np.concatenate(rows, axis=0)

    raise ValueError(f"Cannot extract weight matrix from probe class '{cls}'")


def preprocess_weight_matrix(W: np.ndarray, probe_type: str) -> tuple[np.ndarray, str]:
    """Return a float64 matrix with architecture-specific invariances removed."""
    W = np.asarray(W, dtype=np.float64)
    if probe_type == "logistic":
        # A common vector added to every softmax class is non-identifiable.
        return W - W.mean(axis=0, keepdims=True), "class_mean_centered"
    return W, "none"


# ── Weight-subspace core ─────────────────────────────────────────────────────

def _svd_basis(M: np.ndarray, k: int) -> dict:
    """Compute a numerically ranked top-k right-singular-vector basis.

    M shape: [rows, features]
    The numerical-rank tolerance follows ``numpy.linalg.matrix_rank``. No
    architecture-independent ``rank - 1`` reduction is applied.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2 or min(M.shape) < 1:
        raise ValueError(f"Expected a non-empty 2-D matrix, got shape {M.shape}.")
    if k < 1:
        raise ValueError(f"k must be positive, got {k}.")
    if not np.isfinite(M).all():
        raise ValueError("Weight matrix contains NaN or infinite values.")

    _, singular_values, Vt = np.linalg.svd(M, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0.0:
        numerical_rank = 0
        tolerance = 0.0
    else:
        tolerance = max(M.shape) * np.finfo(np.float64).eps * singular_values[0]
        numerical_rank = int(np.sum(singular_values > tolerance))

    k_used = min(int(k), numerical_rank)
    return {
        "basis": Vt[:k_used].T,
        "singular_values": singular_values,
        "numerical_rank": numerical_rank,
        "rank_tolerance": float(tolerance),
        "k_used": k_used,
    }


def _svd_truncate(M: np.ndarray, k: int) -> np.ndarray:
    """Return the numerically ranked top-k right singular vectors of ``M``."""
    return _svd_basis(M, k)["basis"]


def svcca_similarity(A: np.ndarray, B: np.ndarray, k: int = 20) -> dict:
    """Compute mean principal-angle cosine between two weight row spaces.

    A, B: [out_dim, in_dim] — rows are directions in representation space.

    After retaining up to ``k`` numerically nonzero right singular vectors, the
    singular values of ``V_A.T @ V_B`` are the cosines of the subspaces'
    principal angles. This is not statistical CCA or activation SVCCA.

    Returns dict with mean_corr, all_corrs, k_used.
    """
    svd_a = _svd_basis(A, k)
    svd_b = _svd_basis(B, k)
    Va = svd_a["basis"]  # [d, k]
    Vb = svd_b["basis"]  # [d, k]

    k_actual = min(Va.shape[1], Vb.shape[1])
    Va = Va[:, :k_actual]
    Vb = Vb[:, :k_actual]

    if k_actual < 1:
        return {
            "mean_corr": float("nan"),
            "all_corrs": [],
            "k_used": k_actual,
            "a_svd": svd_a,
            "b_svd": svd_b,
        }

    try:
        # Cross-Gram matrix of the two orthonormal bases in representation space.
        cross_cov = Va.T @ Vb  # [k, k]
        # Its singular values are cosines of the subspaces' principal angles.
        sv = np.linalg.svd(cross_cov, compute_uv=False)
        if np.any(sv > 1.0 + 1e-10):
            raise ValueError(f"Principal-angle cosine exceeded 1: max={sv.max():.12g}")
        # Clip only floating-point noise at the mathematical boundary.
        sv = np.clip(sv, 0.0, 1.0).tolist()
        return {
            "mean_corr": float(np.mean(sv)),
            "all_corrs": [float(s) for s in sv],
            "k_used": k_actual,
            "a_svd": svd_a,
            "b_svd": svd_b,
        }
    except Exception as e:
        return {
            "mean_corr": float("nan"),
            "all_corrs": [],
            "k_used": k_actual,
            "a_svd": svd_a,
            "b_svd": svd_b,
            "error": str(e),
        }


def svcca_on_projections(
    W_gt: np.ndarray,
    W_out: np.ndarray,
    activations: np.ndarray,
    k: int = 20,
) -> dict:
    """SVCCA on activation projections: compares what each probe 'sees' in hidden space.

    activations: [n_samples, d]
    """
    P_gt = activations @ W_gt.T    # [n, out_gt]
    P_out = activations @ W_out.T  # [n, out_out]

    # SVD-truncate the projection matrices to find their principal directions
    # in probe-output space so the projected matrices stay shape-compatible.
    Va = _svd_truncate(P_gt, k)   # [out_gt, k]
    Vb = _svd_truncate(P_out, k)  # [out_out, k]

    # Project activations onto these bases: [n, k]
    Pa_proj = P_gt @ Va
    Pb_proj = P_out @ Vb

    k_actual = min(Va.shape[1], Vb.shape[1], Pa_proj.shape[1], Pb_proj.shape[1])
    if k_actual < 1:
        return {"mean_corr": float("nan"), "k_used": k_actual}

    try:
        # Normalise columns to unit variance before cross-covariance
        def _col_norm(M):
            std = M.std(axis=0, keepdims=True)
            std[std == 0] = 1.0
            return M / std

        Pa_n = _col_norm(Pa_proj[:, :k_actual])
        Pb_n = _col_norm(Pb_proj[:, :k_actual])

        cross_cov = Pa_n.T @ Pb_n / max(Pa_n.shape[0] - 1, 1)  # [k, k]
        sv = np.linalg.svd(cross_cov, compute_uv=False)
        sv = np.clip(sv, 0.0, 1.0).tolist()
        return {"mean_corr": float(np.mean(sv)), "k_used": k_actual, "all_corrs": [float(s) for s in sv]}
    except Exception as e:
        return {"mean_corr": float("nan"), "k_used": k_actual, "error": str(e)}


# ── probe discovery ───────────────────────────────────────────────────────────

def build_probe_regex(datasets: list[str]) -> re.Pattern[str]:
    dataset_fragment = dataset_regex_fragment(datasets)
    return re.compile(
        r"^(?P<probe_type>linear|mlp|logistic|circular)"
        rf"_(?P<dataset>{dataset_fragment})"
        r"_(?P<model>.+?)"
        r"_(?P<supervision>gt|output)_probe_best_layer_(?P<layer>\d+)\.pt$"
    )


def discover_probe_pairs(results_dir: Path, probe_re: re.Pattern[str], probe_type_filter=None):
    """Return list of (gt_path, out_path, meta_dict) for matched gt/output probe pairs."""
    pairs = []
    # Build index: (probe_type, dataset, model, layer) → path
    index = {}
    for f in sorted(results_dir.iterdir()):
        m = probe_re.match(f.name)
        if m is None:
            continue
        pt = m.group("probe_type")
        if probe_type_filter and pt not in probe_type_filter:
            continue
        key = (pt, m.group("dataset"), m.group("model"))
        supervision = m.group("supervision")
        layer = int(m.group("layer"))
        index.setdefault(key, {})[supervision] = (f, layer)

    for (probe_type, dataset, model), sups in index.items():
        if "gt" in sups and "output" in sups:
            gt_path, gt_layer = sups["gt"]
            out_path, out_layer = sups["output"]
            pairs.append({
                "gt_path": gt_path,
                "out_path": out_path,
                "probe_type": probe_type,
                "dataset": dataset,
                "model": model,
                "gt_layer": gt_layer,
                "out_layer": out_layer,
                "results_dir": str(results_dir),
                "seed": _extract_seed(results_dir.name),
            })
    return pairs


def _extract_seed(dir_name: str) -> str:
    m = re.search(r"SEED_(\d+)", dir_name, re.IGNORECASE)
    return m.group(1) if m else "?"


def _find_activation_file(results_dir: Path, model: str, dataset: str) -> Path | None:
    """Locate the hidden_states .pt file for a given model+dataset combination."""
    candidates = [
        results_dir / f"{model}_{dataset}_hidden_states.pt",
        _REPO_ROOT / "scripts" / "generate_response_and_activation" / f"{model}_{dataset}_hidden_states.pt",
        _PKG_DIR / "generate_response_and_activation" / f"{model}_{dataset}_hidden_states.pt",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_activations_matrix(act_path: Path, layer_idx: int) -> np.ndarray | None:
    """Load activation .pt (dict of id→tuple of layer tensors) and return [n, d] numpy array."""
    try:
        data = torch.load(act_path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"  [WARN] Could not load activations {act_path}: {e}")
        return None

    rows = []
    for sample_id, layers in data.items():
        if not isinstance(layers, (tuple, list)) or layer_idx >= len(layers):
            continue
        t = layers[layer_idx]
        if isinstance(t, torch.Tensor):
            rows.append(t.float().view(-1).numpy())

    if not rows:
        return None
    return np.stack(rows, axis=0)  # [n, d]


# ── main analysis ─────────────────────────────────────────────────────────────

def analyse_pair(pair: dict, k: int = 20, with_activations: bool = True) -> dict:
    """Run weight-subspace and optional activation analyses for one probe pair."""
    result = {
        "seed": pair["seed"],
        "model": pair["model"],
        "dataset": pair["dataset"],
        "probe_type": pair["probe_type"],
        "gt_layer": pair["gt_layer"],
        "out_layer": pair["out_layer"],
        "same_layer": pair["gt_layer"] == pair["out_layer"],
        "requested_k": k,
        "gt_checkpoint": str(pair["gt_path"]),
        "out_checkpoint": str(pair["out_path"]),
    }

    try:
        probe_gt = torch.load(pair["gt_path"], map_location="cpu", weights_only=False)
        probe_out = torch.load(pair["out_path"], map_location="cpu", weights_only=False)
    except Exception as e:
        result["error"] = str(e)
        return result

    W_gt, gt_preprocessing = preprocess_weight_matrix(
        extract_weight_matrix(probe_gt), pair["probe_type"]
    )
    W_out, out_preprocessing = preprocess_weight_matrix(
        extract_weight_matrix(probe_out), pair["probe_type"]
    )
    result["weight_preprocessing"] = gt_preprocessing
    if gt_preprocessing != out_preprocessing:
        result["error"] = "Mismatched weight preprocessing between probe pair."
        return result

    # ── weight-subspace principal-angle similarity ───────────────────────────
    ws = svcca_similarity(W_gt, W_out, k=k)
    result["weight_svcca"] = ws["mean_corr"]
    result["weight_svcca_k"] = ws["k_used"]
    result["weight_all_corrs"] = json.dumps(ws["all_corrs"], separators=(",", ":"))
    result["gt_numerical_rank"] = ws["a_svd"]["numerical_rank"]
    result["out_numerical_rank"] = ws["b_svd"]["numerical_rank"]
    result["gt_rank_tolerance"] = ws["a_svd"]["rank_tolerance"]
    result["out_rank_tolerance"] = ws["b_svd"]["rank_tolerance"]
    result["gt_singular_values"] = json.dumps(
        ws["a_svd"]["singular_values"].tolist(), separators=(",", ":")
    )
    result["out_singular_values"] = json.dumps(
        ws["b_svd"]["singular_values"].tolist(), separators=(",", ":")
    )
    if "error" in ws:
        result["error"] = ws["error"]

    # ── activation-space SVCCA (uses gt_layer activations) ───────────────────
    if with_activations:
        act_path = _find_activation_file(
            Path(pair["results_dir"]), pair["model"], pair["dataset"]
        )
        if act_path is not None:
            # Use gt_layer activations (where gt_probe operates)
            X = load_activations_matrix(act_path, pair["gt_layer"])
            if X is not None and X.shape[0] >= 10:
                # Need W_out to have same input dim as W_gt; skip if layer mismatch makes d differ
                if W_gt.shape[1] == W_out.shape[1]:
                    ap = svcca_on_projections(W_gt, W_out, X, k=k)
                    result["activ_svcca"] = ap["mean_corr"]
                    result["activ_svcca_k"] = ap["k_used"]
                else:
                    result["activ_svcca"] = float("nan")
                    result["activ_svcca_note"] = "hidden_dim_mismatch"
            else:
                result["activ_svcca"] = float("nan")
                result["activ_svcca_note"] = f"too_few_samples ({X.shape[0] if X is not None else 0})"
        else:
            result["activ_svcca"] = float("nan")
            result["activ_svcca_note"] = "no_activation_file"
    else:
        result["activ_svcca"] = float("nan")
        result["activ_svcca_k"] = float("nan")
        result["activ_svcca_note"] = "disabled"

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Weight-subspace comparison of gt_probe vs output_probe")
    parser.add_argument(
        "--results_dir", type=str, default="",
        help="Path to a single probing_results_SEED_* directory."
    )
    parser.add_argument(
        "--all_seeds", action="store_true",
        help="Scan all probing_results_SEED_* directories in the package results root."
    )
    parser.add_argument(
        "--probe_type", type=str, nargs="+", choices=list(PROBE_TYPES),
        help="Restrict to specific probe type(s). Default: all."
    )
    parser.add_argument(
        "--k", type=int, default=20,
        help="Maximum number of weight-subspace components (default: 20)."
    )
    parser.add_argument(
        "--no_activations", action="store_true",
        help="Skip the separate activation-projection analysis (weight space only)."
    )
    parser.add_argument(
        "--output_csv", type=str, default="",
        help="Optional path to save results CSV."
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        choices=list(SUPPORTED_DATASETS),
        default=None,
        help="Dataset subset to include. Default: the four synthetic datasets.",
    )
    args = parser.parse_args()
    selected_datasets = resolve_datasets(args.datasets, default=DEFAULT_ANALYSIS_DATASETS)
    probe_re = build_probe_regex(selected_datasets)

    # Collect results directories
    if args.all_seeds:
        results_dirs = discover_seed_result_dirs(
            [
                _REPO_ROOT / "scripts",
                Path.cwd(),
                _PKG_DIR,
            ]
        )
    elif args.results_dir:
        results_dirs = [Path(args.results_dir)]
    else:
        results_dirs = discover_seed_result_dirs(
            [
                _REPO_ROOT / "scripts",
                Path.cwd(),
                _PKG_DIR,
            ]
        )

    if not results_dirs:
        print("[ERROR] No probing_results_SEED_* directories found.")
        sys.exit(1)

    all_pairs = []
    for rd in results_dirs:
        pairs = discover_probe_pairs(rd, probe_re, probe_type_filter=args.probe_type)
        all_pairs.extend(pairs)

    if not all_pairs:
        print("[ERROR] No matched gt/output probe pairs found.")
        sys.exit(1)

    print(f"\nFound {len(all_pairs)} probe pairs across {len(results_dirs)} seed dir(s).\n")
    print(f"{'Seed':>5} {'Model':<30} {'Dataset':<8} {'Probe':>5} "
          f"{'GT_L':>5} {'Out_L':>5} {'k':>3} {'W-SUBSPACE':>11} {'A-SVCCA':>9}")
    print("-" * 105)

    all_results = []
    for pair in all_pairs:
        r = analyse_pair(pair, k=args.k, with_activations=not args.no_activations)
        all_results.append(r)

        w_score = r.get("weight_svcca", float("nan"))
        a_score = r.get("activ_svcca", float("nan"))

        w_str = f"{w_score:.3f}" if np.isfinite(w_score) else "  N/A"
        a_str = f"{a_score:.3f}" if np.isfinite(a_score) else "  N/A"

        print(
            f"{r['seed']:>5} {r['model']:<30} {_dataset_label(r['dataset']):<8} {_probe_label(r['probe_type']):>5} "
            f"{r['gt_layer']:>5} {r['out_layer']:>5} {r.get('weight_svcca_k', 0):>3} {w_str:>11} {a_str:>9}"
        )

    # ── summary statistics ────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("WEIGHT-SUBSPACE PRINCIPAL-ANGLE SUMMARY")
    print("=" * 80)

    for pt in PROBE_TYPES:
        subset = [r for r in all_results if r["probe_type"] == pt]
        scores = [r["weight_svcca"] for r in subset if np.isfinite(r.get("weight_svcca", float("nan")))]
        if scores:
            print(f"  {_probe_label(pt):<12}  n={len(scores):>3}  mean={np.mean(scores):.3f}  "
                  f"std={np.std(scores):.3f}  "
                  f"min={np.min(scores):.3f}  max={np.max(scores):.3f}")

    print()
    all_w = [r["weight_svcca"] for r in all_results if np.isfinite(r.get("weight_svcca", float("nan")))]
    all_a = [r["activ_svcca"] for r in all_results if np.isfinite(r.get("activ_svcca", float("nan")))]
    if all_w:
        print(f"  Overall weight-subspace:  mean={np.mean(all_w):.3f}  std={np.std(all_w):.3f}")
    if all_a:
        print(f"  Overall activation-SVCCA: mean={np.mean(all_a):.3f}  std={np.std(all_a):.3f}")

    same_layer_w = [r["weight_svcca"] for r in all_results
                    if r.get("same_layer") and np.isfinite(r.get("weight_svcca", float("nan")))]
    diff_layer_w = [r["weight_svcca"] for r in all_results
                    if not r.get("same_layer") and np.isfinite(r.get("weight_svcca", float("nan")))]
    if same_layer_w:
        print(f"\n  [Same best-layer]  n={len(same_layer_w)}  mean={np.mean(same_layer_w):.3f}")
    if diff_layer_w:
        print(f"  [Diff best-layer]  n={len(diff_layer_w)}  mean={np.mean(diff_layer_w):.3f}")


    # ── save CSV ───────────────────────────────────────────────────────────────
    csv_path = args.output_csv or str(_ANALYSIS_DIR / "svcca_results.csv")
    csv_parent = Path(csv_path).parent
    csv_parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "seed", "model", "dataset", "probe_type",
        "gt_layer", "out_layer", "same_layer",
        "requested_k", "weight_preprocessing",
        "weight_svcca", "weight_svcca_k",
        "weight_all_corrs",
        "gt_numerical_rank", "out_numerical_rank",
        "gt_rank_tolerance", "out_rank_tolerance",
        "gt_singular_values", "out_singular_values",
        "activ_svcca", "activ_svcca_k", "activ_svcca_note",
        "error",
        "gt_checkpoint", "out_checkpoint",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nResults saved to: {csv_path}")

    metadata_path = Path(csv_path).with_suffix(".metadata.json")
    metadata = {
        "metric": "mean cosine of principal angles between truncated weight row spaces",
        "requested_k": args.k,
        "datasets": selected_datasets,
        "probe_types": list(args.probe_type or PROBE_TYPES),
        "activation_analysis_enabled": not args.no_activations,
        "logistic_preprocessing": "subtract mean class-weight vector before SVD",
        "mlp_weight_scope": "fc1.weight row space only; not the complete MLP function",
        "svd_dtype": "float64",
        "rank_rule": "max(shape) * float64_eps * largest_singular_value",
        "checkpoint_selection_warning": (
            "Inputs are independently test-selected best-layer checkpoints; "
            "gt_layer and out_layer may differ."
        ),
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")
    print(f"Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
