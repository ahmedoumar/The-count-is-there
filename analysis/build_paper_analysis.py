#!/usr/bin/env python3
"""Build full paper analysis bundle for detector-guided correction and probe results."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plots_style import apply_plot_style, close_fig, savefig_both
from dataset_config import (
    DATASET_LABELS,
    DEFAULT_ANALYSIS_DATASETS,
    SUPPORTED_DATASETS,
    dataset_regex_fragment,
    default_seed_results_globs,
    resolve_datasets,
    resolve_seed_result_dirs,
)

try:
    import seaborn as sns
except Exception:  # pragma: no cover
    sns = None

SUPPORTED_MODEL_NAMES = (
    "InternVL2-1B",
    "Qwen3-VL-2B-Instruct",
    "InternVL2-4B",
    "Qwen3-VL-8B-Instruct",
)
MODEL_NAME_PATTERN = "|".join(re.escape(name) for name in SUPPORTED_MODEL_NAMES)
DATASET_ORDER = list(DEFAULT_ANALYSIS_DATASETS)
DETECTOR_ORDER = ["mlp", "logistic_seperately", "circular_jointly", "circular_seperately"]
PROBE_ARCH_ORDER = ["linear", "logistic", "circular", "mlp"]
MODEL_ORDER = list(SUPPORTED_MODEL_NAMES)
MODEL_SHORT_LABELS = {
    "InternVL2-1B": "IV2-1B",
    "Qwen3-VL-2B-Instruct": "Q3-2B",
    "InternVL2-4B": "IV2-4B",
    "Qwen3-VL-8B-Instruct": "Q3-8B",
}

PROBE_ARCH_LABELS = {
    "linear": "Lin",
    "logistic": "Log",
    "circular": "Circ",
    "mlp": "MLP",
}
DETECTOR_LABELS = {
    "mlp": "MLP",
    "logistic_seperately": "Log-S",
    "circular_jointly": "Circ-J",
    "circular_seperately": "Circ-S",
}

PROBE_ARCH_LABEL_ORDER = [PROBE_ARCH_LABELS[a] for a in PROBE_ARCH_ORDER]
DETECTOR_LABEL_ORDER = [DETECTOR_LABELS[d] for d in DETECTOR_ORDER]
DATASET_LABEL_ORDER = [DATASET_LABELS[d] for d in DATASET_ORDER]
CORRECTION_FILE_RE: re.Pattern[str]
BASELINE_FILE_RE: re.Pattern[str]
PROBE_FILE_RE: re.Pattern[str]
DETECTOR_LAYER_FILE_RE: re.Pattern[str]


def configure_selected_datasets(datasets: Sequence[str]) -> None:
    """Update dataset-dependent globals and filename regexes for one run."""
    global DATASET_ORDER
    global DATASET_LABEL_ORDER
    global CORRECTION_FILE_RE
    global BASELINE_FILE_RE
    global PROBE_FILE_RE
    global DETECTOR_LAYER_FILE_RE

    DATASET_ORDER = list(datasets)
    DATASET_LABEL_ORDER = [DATASET_LABELS[d] for d in DATASET_ORDER]
    dataset_fragment = dataset_regex_fragment(DATASET_ORDER)

    CORRECTION_FILE_RE = re.compile(
        r"self_correction_results__msg_stronger__source_error_detector_detailed_results_"
        r"(mlp|circular_seperately|logistic_seperately|circular_jointly)_"
        rf"({dataset_fragment})_(.+)\.json$"
    )
    BASELINE_FILE_RE = re.compile(
        r"self_correction_results__msg_stronger__source_"
        r"(naive_baseline|random_k)_error_detector_detailed_results_"
        r"(mlp|circular_seperately|logistic_seperately|circular_jointly)_"
        rf"({dataset_fragment})_(.+)\.json$"
    )
    PROBE_FILE_RE = re.compile(
        r"test_(linear|logistic|circular|mlp)_metadata_"
        r"(gt_probe|output_probe)_"
        rf"({dataset_fragment})_"
        rf"({MODEL_NAME_PATTERN})\.json$"
    )
    DETECTOR_LAYER_FILE_RE = re.compile(
        r"test_(mlp|circular_seperately|logistic_seperately|circular_jointly)_metadata_error_detection_"
        rf"({dataset_fragment})_"
        rf"({MODEL_NAME_PATTERN})\.json$"
    )


configure_selected_datasets(DEFAULT_ANALYSIS_DATASETS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build paper analysis bundle.")
    parser.add_argument(
        "--seed_results_glob",
        nargs="+",
        default=default_seed_results_globs(),
        help="One or more seed result directories or glob patterns.",
    )
    parser.add_argument(
        "--epoch2k_dir",
        # original: default="arithmetic-error-probing/probing_results_2K_epochs_seed_42",
        default="scripts/probing_results_2K_epochs_seed_42",
        help="2K epoch comparison directory.",
    )
    parser.add_argument(
        "--epoch10k_dir",
        # original: default="arithmetic-error-probing/probing_results_10K_epochs_seed_42",
        default="scripts/probing_results_10K_epochs_seed_42",
        help="10K epoch comparison directory.",
    )
    parser.add_argument(
        "--out_dir",
        # original: default="analysis_tmp/paper_analysis",
        default="analysis",
        help="Output directory for tables, json, and plots.",
    )
    parser.add_argument(
        "--bootstrap_samples",
        type=int,
        default=10000,
        help="Number of bootstrap samples.",
    )
    parser.add_argument(
        "--perm_samples",
        type=int,
        default=200000,
        help="Number of permutation samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260218,
        help="Random seed for all stochastic analyses.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        choices=list(SUPPORTED_DATASETS),
        default=None,
        help=(
            "Dataset subset to include. Default: the four synthetic counting datasets. "
            "Use `--datasets countbench` for CountBench-only analysis."
        ),
    )
    return parser.parse_args()


def _safe_float(x: object) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _safe_int(x: object) -> int:
    try:
        return int(x)
    except Exception:
        return 0


def _order_model_col(df: pd.DataFrame, col: str = "model") -> pd.DataFrame:
    """Return a copy with model column set to the global ordered categorical."""
    if col not in df.columns:
        return df.copy()
    out = df.copy()
    out[col] = pd.Categorical(out[col], categories=MODEL_ORDER, ordered=True)
    return out


def _add_display_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "architecture" in out.columns:
        out["architecture_label"] = out["architecture"].map(PROBE_ARCH_LABELS).fillna(out["architecture"])
    if "detector" in out.columns:
        out["detector_label"] = out["detector"].map(DETECTOR_LABELS).fillna(out["detector"])
    if "dataset" in out.columns:
        out["dataset_label"] = out["dataset"].map(DATASET_LABELS).fillna(out["dataset"])
    return out


def _clean_legend(ax: plt.Axes) -> None:
    legend = ax.get_legend()
    if legend is None:
        return
    replacements = {
        "architecture_label": "Architecture",
        "detector_label": "Detector",
        "dataset_label": "Dataset",
        "model": "Model",
        **MODEL_SHORT_LABELS,
    }
    title = legend.get_title()
    if title is not None:
        title.set_text(replacements.get(title.get_text(), title.get_text()))
    for text in legend.get_texts():
        text.set_text(replacements.get(text.get_text(), text.get_text()))


def _compact_legend(ax: plt.Axes, *, fontsize: float = 8.5, title_fontsize: float = 9.0) -> None:
    """Reduce legend footprint for dense scatter plots."""
    legend = ax.get_legend()
    if legend is None:
        return
    legend.set_frame_on(True)
    for text in legend.get_texts():
        text.set_fontsize(fontsize)
    title = legend.get_title()
    if title is not None:
        title.set_fontsize(title_fontsize)
    legend._legend_box.sep = 4
    try:
        legend.set_alignment("left")
    except Exception:
        pass
    legend.set_bbox_to_anchor((0.01, 0.01))
    legend._loc = 3


def _set_unit_interval(ax: plt.Axes, axis: str = "y") -> None:
    """Clamp F1/accuracy-style axes to the standard [0, 1] interval."""
    if axis == "x":
        ax.set_xlim(0.0, 1.0)
    elif axis == "y":
        ax.set_ylim(0.0, 1.0)
    else:
        raise ValueError(f"Unsupported axis '{axis}'")


def _subplots_for_models(
    *,
    width_per_model: float = 4.5,
    height: float = 4.0,
    sharey: bool = True,
) -> Tuple[plt.Figure, np.ndarray]:
    n_models = len(MODEL_ORDER)
    fig, axes = plt.subplots(1, n_models, figsize=(width_per_model * n_models, height), sharey=sharey)
    return fig, np.atleast_1d(axes)


def _count_corrected_tp(details: Sequence[dict]) -> int:
    corrected = 0
    for d in details:
        was_correct = d.get("was_correct")
        is_now_correct = d.get("is_now_correct")
        status = d.get("status")
        if was_correct is False and is_now_correct is True:
            corrected += 1
        elif status == "corrected":
            corrected += 1
    return corrected


def _count_preserved_fp(details: Sequence[dict]) -> int:
    preserved = 0
    for d in details:
        was_correct = d.get("was_correct")
        is_now_correct = d.get("is_now_correct")
        status = d.get("status")
        if was_correct is True and is_now_correct is True:
            preserved += 1
        elif status != "error" and d.get("corrected_value") == d.get("expected_value"):
            preserved += 1
    return preserved


def _count_introduced_errors_fp(details: Sequence[dict]) -> int:
    introduced = 0
    for d in details:
        was_correct = d.get("was_correct")
        is_now_correct = d.get("is_now_correct")
        status = d.get("status")
        if was_correct is True and is_now_correct is False:
            introduced += 1
        elif status != "error" and d.get("corrected_value") != d.get("expected_value"):
            introduced += 1
    return introduced


def parse_correction_runs(seed_dirs: Sequence[Path]) -> pd.DataFrame:
    rows: List[dict] = []
    for seed_dir in seed_dirs:
        seed_match = re.search(r"SEED_(\d+)$", seed_dir.name)
        if not seed_match:
            continue
        seed = int(seed_match.group(1))
        for p in sorted(seed_dir.glob("self_correction_results__msg_stronger__source_error_detector_detailed_results_*.json")):
            m = CORRECTION_FILE_RE.match(p.name)
            if not m:
                continue
            detector, dataset, model = m.groups()
            with p.open("r") as f:
                payload = json.load(f)

            counts = payload.get("counts", {})
            metrics = payload.get("metrics", {})
            tp_details = payload.get("true_positives_correction", [])
            fp_details = payload.get("false_positives_correction", [])

            tp = _safe_int(counts.get("tp"))
            fp = _safe_int(counts.get("fp"))
            tn = _safe_int(counts.get("tn"))
            fn = _safe_int(counts.get("fn"))
            total = _safe_int(counts.get("total"))

            acc_before = _safe_float(metrics.get("accuracy_before"))
            acc_after = _safe_float(metrics.get("accuracy_after"))
            tp_rate = _safe_float(metrics.get("tp_correction_rate"))
            fp_pres_rate = _safe_float(metrics.get("fp_preservation_rate"))

            corrected_tp = _count_corrected_tp(tp_details)
            preserved_fp = _count_preserved_fp(fp_details)
            introduced_fp_errors = _count_introduced_errors_fp(fp_details)

            # Sanity fallback from counts if details parsing failed.
            if corrected_tp == 0 and tp > 0 and not math.isnan(tp_rate):
                corrected_tp = int(round(tp_rate * tp))
            if preserved_fp == 0 and fp > 0 and not math.isnan(fp_pres_rate):
                preserved_fp = int(round(fp_pres_rate * fp))

            net_gain = corrected_tp - introduced_fp_errors
            delta_acc_pp = (acc_after - acc_before) * 100.0
            combined_pct = (0.7 * tp_rate + 0.3 * fp_pres_rate) * 100.0

            p_improve, p_two_sided = mcnemar_exact(introduced_fp_errors, corrected_tp)

            rows.append(
                {
                    "seed": seed,
                    "model": model,
                    "dataset": dataset,
                    "detector": detector,
                    "source_file": str(p),
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "total": total,
                    "accuracy_before": acc_before,
                    "accuracy_after": acc_after,
                    "delta_acc_pp": delta_acc_pp,
                    "tp_correction_rate": tp_rate,
                    "tp_correction_rate_pct": tp_rate * 100.0,
                    "fp_preservation_rate": fp_pres_rate,
                    "fp_preservation_rate_pct": fp_pres_rate * 100.0,
                    "combined_effectiveness_pct": combined_pct,
                    "corrected_tp": corrected_tp,
                    "preserved_fp": preserved_fp,
                    "introduced_fp_errors": introduced_fp_errors,
                    "net_gain": net_gain,
                    "mcnemar_p_improve": p_improve,
                    "mcnemar_p_two_sided": p_two_sided,
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["model", "dataset", "detector", "seed"]).reset_index(drop=True)
    return df


def parse_baseline_runs(seed_dirs: Sequence[Path]) -> pd.DataFrame:
    """Parse naive-baseline and random-K baseline JSON results.

    Returns a DataFrame with columns:
        seed, model, dataset, detector, baseline_type,
        accuracy_before, accuracy_after, delta_acc_pp,
        randomk_k, randomk_intervention_rate
    Each row corresponds to one (seed, model, dataset, detector, baseline_type) combination.
    """
    rows: List[dict] = []
    for seed_dir in seed_dirs:
        seed_match = re.search(r"SEED_(\d+)$", seed_dir.name)
        if not seed_match:
            continue
        seed = int(seed_match.group(1))

        for btype_prefix in ("naive_baseline", "random_k"):
            pattern = f"self_correction_results__msg_stronger__source_{btype_prefix}_error_detector_detailed_results_*.json"
            for p in sorted(seed_dir.glob(pattern)):
                m = BASELINE_FILE_RE.match(p.name)
                if not m:
                    continue
                baseline_type, detector, dataset, model = m.groups()

                with p.open("r") as f:
                    payload = json.load(f)

                metrics = payload.get("metrics", {})
                acc_before = _safe_float(metrics.get("accuracy_before"))
                acc_after = _safe_float(metrics.get("accuracy_after"))
                delta_pp = (acc_after - acc_before) * 100.0

                row = {
                    "seed": seed,
                    "model": model,
                    "dataset": dataset,
                    "detector": detector,
                    "baseline_type": baseline_type,
                    "bl_accuracy_before": acc_before,
                    "bl_accuracy_after": acc_after,
                    "bl_delta_acc_pp": delta_pp,
                }

                # Random-K has budget info.
                if baseline_type == "random_k":
                    row["randomk_k"] = _safe_int(payload.get("k"))
                    row["randomk_intervention_rate"] = _safe_float(
                        payload.get("intervention_rate")
                    )
                else:
                    row["randomk_k"] = np.nan
                    row["randomk_intervention_rate"] = np.nan

                rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            ["baseline_type", "model", "dataset", "detector", "seed"]
        ).reset_index(drop=True)
    return df


def parse_probe_metadata(seed_dirs: Sequence[Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    layer_rows: List[dict] = []
    summary_rows: List[dict] = []
    for seed_dir in seed_dirs:
        seed_match = re.search(r"SEED_(\d+)$", seed_dir.name)
        if not seed_match:
            continue
        seed = int(seed_match.group(1))
        for p in sorted(seed_dir.glob("test_*_metadata_*_probe_*.json")):
            m = PROBE_FILE_RE.match(p.name)
            if not m:
                continue
            arch, task, dataset, model = m.groups()
            with p.open("r") as f:
                payload = json.load(f)
            if not isinstance(payload, list) or not payload:
                continue

            tmp = []
            for row in payload:
                layer = _safe_int(row.get("layer"))
                acc = _safe_float(row.get("accuracy"))
                prec = _safe_float(row.get("precision"))
                rec = _safe_float(row.get("recall"))
                f1 = _safe_float(row.get("f1"))
                if math.isnan(acc) and math.isnan(f1):
                    continue
                out = {
                    "seed": seed,
                    "model": model,
                    "dataset": dataset,
                    "architecture": arch,
                    "task": task,
                    "layer": layer,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "source_file": str(p),
                }
                tmp.append(out)
                layer_rows.append(out)

            if not tmp:
                continue

            tmp_df = pd.DataFrame(tmp)
            best_f1 = tmp_df.sort_values(["f1", "layer"], ascending=[False, True]).iloc[0]
            best_acc = tmp_df.sort_values(["accuracy", "layer"], ascending=[False, True]).iloc[0]
            final = tmp_df.sort_values("layer").iloc[-1]
            summary_rows.append(
                {
                    "seed": seed,
                    "model": model,
                    "dataset": dataset,
                    "architecture": arch,
                    "task": task,
                    # Use F1 as the primary probe-quality selection metric.
                    "best_layer": int(best_f1["layer"]),
                    "best_f1": float(best_f1["f1"]),
                    "best_precision": float(best_f1["precision"]),
                    "best_recall": float(best_f1["recall"]),
                    "best_accuracy_at_best_f1": float(best_f1["accuracy"]),
                    "best_accuracy": float(best_acc["accuracy"]),
                    "best_accuracy_layer": int(best_acc["layer"]),
                    "mean_layer_f1": float(tmp_df["f1"].mean()),
                    "mean_layer_accuracy": float(tmp_df["accuracy"].mean()),
                    "final_layer": int(final["layer"]),
                    "final_layer_f1": float(final["f1"]),
                    "final_layer_accuracy": float(final["accuracy"]),
                    "num_layers": int(tmp_df["layer"].nunique()),
                    "source_file": str(p),
                }
            )

    return pd.DataFrame(layer_rows), pd.DataFrame(summary_rows)


def parse_detector_layer_metadata(seed_dirs: Sequence[Path]) -> pd.DataFrame:
    rows: List[dict] = []
    for seed_dir in seed_dirs:
        seed_match = re.search(r"SEED_(\d+)$", seed_dir.name)
        if not seed_match:
            continue
        seed = int(seed_match.group(1))
        for p in sorted(seed_dir.glob("test_*_metadata_error_detection_*.json")):
            m = DETECTOR_LAYER_FILE_RE.match(p.name)
            if not m:
                continue
            detector, dataset, model = m.groups()
            with p.open("r") as f:
                payload = json.load(f)
            for row in payload:
                rows.append(
                    {
                        "seed": seed,
                        "model": model,
                        "dataset": dataset,
                        "detector": detector,
                        "layer": _safe_int(row.get("layer")),
                        "accuracy": _safe_float(row.get("accuracy")),
                        "precision": _safe_float(row.get("precision")),
                        "recall": _safe_float(row.get("recall")),
                        "f1": _safe_float(row.get("f1")),
                        "source_file": str(p),
                    }
                )
    return pd.DataFrame(rows)


def parse_epoch_comparison(epoch2k_dir: str, epoch10k_dir: str) -> pd.DataFrame:
    def collect(base_dir: str) -> Dict[Tuple[str, str, str], float]:
        out: Dict[Tuple[str, str, str], float] = {}
        base_path = Path(base_dir)
        if not base_path.is_dir():
            print(f"[WARN] Epoch comparison directory not found, skipping: {base_path}")
            return out
        for p in sorted(base_path.glob("self_correction_results__msg_stronger__source_error_detector_detailed_results_*.json")):
            m = CORRECTION_FILE_RE.match(p.name)
            if not m:
                continue
            det, dataset, model = m.groups()
            payload = json.loads(p.read_text())
            before = _safe_float(payload.get("metrics", {}).get("accuracy_before"))
            after = _safe_float(payload.get("metrics", {}).get("accuracy_after"))
            out[(model, dataset, det)] = (after - before) * 100.0
        return out

    d2k = collect(epoch2k_dir)
    d10k = collect(epoch10k_dir)

    rows = []
    models = sorted({k[0] for k in set(d2k.keys()) | set(d10k.keys())})
    datasets = DATASET_ORDER
    detectors = DETECTOR_ORDER
    for model, dataset, det in itertools.product(models, datasets, detectors):
        v2k = d2k.get((model, dataset, det), np.nan)
        v10k = d10k.get((model, dataset, det), np.nan)
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "detector": det,
                "delta_2k_pp": v2k,
                "delta_10k_pp": v10k,
                "change_10k_minus_2k_pp": (v10k - v2k) if not (math.isnan(v2k) or math.isnan(v10k)) else np.nan,
                "is_missing_2k": bool(math.isnan(v2k)),
                "is_missing_10k": bool(math.isnan(v10k)),
            }
        )
    return pd.DataFrame(rows)


def binom_pmf_half(n: int, k: int) -> float:
    return math.comb(n, k) * (0.5**n)


def binom_tail_ge_half(n: int, k: int) -> float:
    return sum(binom_pmf_half(n, i) for i in range(k, n + 1))


def mcnemar_exact(b: int, c: int) -> Tuple[float, float]:
    n = int(b + c)
    if n <= 0:
        return 1.0, 1.0

    # One-sided: H1 c > b
    p_improve = binom_tail_ge_half(n, int(c))

    # Two-sided exact binomial (same convention as binomtest).
    k = int(c)
    p_obs = binom_pmf_half(n, k)
    p_two = sum(binom_pmf_half(n, i) for i in range(n + 1) if binom_pmf_half(n, i) <= p_obs + 1e-15)
    p_two = min(1.0, p_two)
    return float(p_improve), float(p_two)


def benjamini_hochberg(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(np.nan_to_num(p, nan=np.inf))
    ranked = p[order]
    q = np.full(n, np.nan, dtype=float)

    valid_mask = ~np.isnan(ranked)
    valid = ranked[valid_mask]
    m = len(valid)
    if m == 0:
        return q.tolist()

    adj = np.empty(m, dtype=float)
    for i in range(m):
        adj[i] = valid[i] * m / (i + 1)
    for i in range(m - 2, -1, -1):
        adj[i] = min(adj[i], adj[i + 1])
    adj = np.clip(adj, 0, 1)

    q_valid = np.full_like(ranked, np.nan, dtype=float)
    q_valid[np.where(valid_mask)[0]] = adj
    q[order] = q_valid
    return q.tolist()


def bootstrap_mean_ci(values: Sequence[float], n_boot: int, rng: np.random.Generator) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return (np.nan, np.nan, np.nan)
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]), float(arr[0]))
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_permutation_test(
    x: Sequence[float], y: Sequence[float], draws: int, rng: np.random.Generator
) -> Tuple[float, float]:
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    mask = ~(np.isnan(xv) | np.isnan(yv))
    d = xv[mask] - yv[mask]
    n = d.size
    if n == 0:
        return (np.nan, np.nan)
    obs = float(d.mean())

    if n <= 20:
        total = 1 << n
        ge = 0
        for mask_bits in range(total):
            s = np.ones(n, dtype=float)
            for i in range(n):
                if (mask_bits >> i) & 1:
                    s[i] = -1.0
            val = float((s * d).mean())
            if abs(val) >= abs(obs) - 1e-15:
                ge += 1
        p = ge / total
        return (obs, float(p))

    ge = 0
    done = 0
    chunk = 10000
    while done < draws:
        c = min(chunk, draws - done)
        signs = rng.choice([-1.0, 1.0], size=(c, n))
        vals = (signs * d).mean(axis=1)
        ge += int(np.sum(np.abs(vals) >= abs(obs) - 1e-15))
        done += c

    p = (ge + 1) / (draws + 1)
    return (obs, float(p))


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return np.nan
    k = min(wins, losses)
    tail = sum(binom_pmf_half(n, i) for i in range(0, k + 1))
    p = min(1.0, 2.0 * tail)
    return float(p)


def rankdata_average(arr: Sequence[float]) -> np.ndarray:
    s = pd.Series(arr)
    return s.rank(method="average").to_numpy(dtype=float)


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return np.nan
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if denom == 0:
        return np.nan
    return float(np.sum(x * y) / denom)


def spearman_with_permutation(
    x: Sequence[float], y: Sequence[float], draws: int, rng: np.random.Generator
) -> Tuple[float, float, int]:
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    mask = ~(np.isnan(xv) | np.isnan(yv))
    xv = xv[mask]
    yv = yv[mask]
    n = xv.size
    if n == 0:
        return (np.nan, np.nan, 0)

    rx = rankdata_average(xv)
    ry = rankdata_average(yv)
    obs = pearson_corr(rx, ry)

    zx = (rx - rx.mean()) / (rx.std(ddof=0) + 1e-12)
    zy = (ry - ry.mean()) / (ry.std(ddof=0) + 1e-12)

    ge = 0
    done = 0
    chunk = 2000
    while done < draws:
        c = min(chunk, draws - done)
        # Build random permutations via argsort(random matrix) for speed.
        perm_idx = np.argsort(rng.random((c, n)), axis=1)
        zy_perm = zy[perm_idx]
        vals = np.mean(zy_perm * zx[None, :], axis=1)
        ge += int(np.sum(np.abs(vals) >= abs(obs) - 1e-15))
        done += c

    p = (ge + 1) / (draws + 1)
    return (float(obs), float(p), int(n))


def summarize_with_ci(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: List[dict] = []
    for keys, g in df.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {k: v for k, v in zip(group_cols, keys)}
        row["n"] = int(len(g))
        for m in metric_cols:
            vals = g[m].to_numpy(dtype=float)
            mean, lo, hi = bootstrap_mean_ci(vals, n_boot=n_boot, rng=rng)
            row[f"{m}_mean"] = mean
            row[f"{m}_sd"] = float(np.nanstd(vals, ddof=1)) if np.sum(~np.isnan(vals)) > 1 else 0.0
            row[f"{m}_ci_low"] = lo
            row[f"{m}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def run_pairwise_tests(
    df: pd.DataFrame,
    category_col: str,
    unit_cols: Sequence[str],
    metric_cols: Sequence[str],
    draws: int,
    rng: np.random.Generator,
    family_name: str,
) -> pd.DataFrame:
    cats = sorted(df[category_col].dropna().unique().tolist())
    rows: List[dict] = []

    for left, right in itertools.combinations(cats, 2):
        row = {"family": family_name, "left": left, "right": right}
        for metric in metric_cols:
            pivot = df.pivot_table(index=list(unit_cols), columns=category_col, values=metric, aggfunc="mean")
            if left not in pivot.columns or right not in pivot.columns:
                row[f"{metric}_n"] = 0
                row[f"{metric}_mean_diff_left_minus_right"] = np.nan
                row[f"{metric}_perm_p"] = np.nan
                row[f"{metric}_wins_left"] = 0
                row[f"{metric}_wins_right"] = 0
                row[f"{metric}_ties"] = 0
                row[f"{metric}_sign_p"] = np.nan
                continue

            pair = pivot[[left, right]].dropna()
            x = pair[left].to_numpy(dtype=float)
            y = pair[right].to_numpy(dtype=float)
            diff = x - y
            wins = int(np.sum(diff > 0))
            losses = int(np.sum(diff < 0))
            ties = int(np.sum(diff == 0))
            sign_p = sign_test(wins, losses)
            obs, p_perm = paired_permutation_test(x, y, draws=draws, rng=rng)

            row[f"{metric}_n"] = int(len(pair))
            row[f"{metric}_mean_diff_left_minus_right"] = obs
            row[f"{metric}_perm_p"] = p_perm
            row[f"{metric}_wins_left"] = wins
            row[f"{metric}_wins_right"] = losses
            row[f"{metric}_ties"] = ties
            row[f"{metric}_sign_p"] = sign_p

        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # BH correction per metric within this family.
    for metric in metric_cols:
        p_col = f"{metric}_perm_p"
        q_col = f"{metric}_perm_q_bh"
        out[q_col] = benjamini_hochberg(out[p_col].tolist())
    return out


def attach_detector_f1(run_df: pd.DataFrame, det_layer_df: pd.DataFrame) -> pd.DataFrame:
    best_f1_df = (
        det_layer_df.groupby(["seed", "model", "dataset", "detector"], as_index=False)
        .agg(detector_best_f1=("f1", "max"))
    )
    return run_df.merge(
        best_f1_df,
        on=["seed", "model", "dataset", "detector"],
        how="left",
        validate="one_to_one",
    )


def build_probe_to_correction_links(run_df: pd.DataFrame, probe_best_df: pd.DataFrame) -> pd.DataFrame:
    corr_aggr = (
        run_df.groupby(["seed", "model", "dataset"], as_index=False)
        .agg(
            correction_mean_delta_pp=("delta_acc_pp", "mean"),
            correction_mean_combined_pct=("combined_effectiveness_pct", "mean"),
        )
    )

    probe_aggr = (
        probe_best_df.groupby(["seed", "model", "dataset", "task"], as_index=False)
        .agg(
            task_mean_best_f1=("best_f1", "mean"),
            task_mean_best_acc=("best_accuracy", "mean"),
            task_mean_best_layer=("best_layer", "mean"),
        )
    )

    pivot = probe_aggr.pivot_table(
        index=["seed", "model", "dataset"],
        columns="task",
        values=["task_mean_best_f1", "task_mean_best_acc", "task_mean_best_layer"],
    )
    pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
    pivot = pivot.reset_index()

    merged = corr_aggr.merge(pivot, on=["seed", "model", "dataset"], how="left")
    merged["gt_minus_output_best_f1"] = (
        merged.get("task_mean_best_f1_gt_probe", np.nan)
        - merged.get("task_mean_best_f1_output_probe", np.nan)
    )
    merged["gt_minus_output_best_acc"] = (
        merged.get("task_mean_best_acc_gt_probe", np.nan)
        - merged.get("task_mean_best_acc_output_probe", np.nan)
    )
    return merged


def draw_detector_plots(
    run_df: pd.DataFrame,
    summary_global_df: pd.DataFrame,
    summary_mdd_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    plot_dir = out_dir / "plots"
    apply_plot_style()
    run_df = _add_display_labels(_order_model_col(run_df))
    summary_global_df = _add_display_labels(summary_global_df)
    summary_mdd_df = _add_display_labels(_order_model_col(summary_mdd_df))

    # 1) Global forest-style error bar plot.
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    data = summary_global_df.sort_values("delta_acc_pp_mean")
    y = np.arange(len(data))
    ax.errorbar(
        data["delta_acc_pp_mean"],
        y,
        xerr=[
            data["delta_acc_pp_mean"] - data["delta_acc_pp_ci_low"],
            data["delta_acc_pp_ci_high"] - data["delta_acc_pp_mean"],
        ],
        fmt="o",
        capsize=3,
        color="#1f77b4",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(data["detector_label"])
    ax.set_xlabel("Delta Accuracy (pp)")
    ax.set_title("Global Detector Effect (Mean with 95% Bootstrap CI)")
    savefig_both(fig, plot_dir, "fig_detector_global_forest")
    close_fig(fig)

    # 2) Heatmap model+dataset x detector.
    heat = summary_mdd_df.copy()
    heat["dataset"] = pd.Categorical(heat["dataset"], categories=DATASET_ORDER, ordered=True)
    heat = heat.sort_values(["model", "dataset", "detector"])
    heat["row"] = heat["model"].astype(str) + " | " + heat["dataset_label"].astype(str)
    desired_rows = [f"{m} | {DATASET_LABELS[d]}" for m in MODEL_ORDER for d in DATASET_ORDER]
    pv = heat.pivot_table(index="row", columns="detector_label", values="delta_acc_pp_mean", aggfunc="mean")
    pv = pv.reindex(index=[r for r in desired_rows if r in pv.index], columns=DETECTOR_LABEL_ORDER)
    if sns is not None:
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        sns.heatmap(pv, annot=True, fmt=".2f", cmap="RdYlGn", center=0.0, ax=ax)
        ax.set_title("Detector Delta Accuracy by Model/Dataset")
        ax.set_xlabel("Detector")
        ax.set_ylabel("Model | Dataset")
        savefig_both(fig, plot_dir, "fig_detector_heatmap_model_dataset")
        close_fig(fig)

    # 3) F1 vs delta scatter.
    p = run_df.dropna(subset=["detector_best_f1", "delta_acc_pp"]).copy()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    if sns is not None:
        sns.scatterplot(
            data=p,
            x="detector_best_f1",
            y="delta_acc_pp",
            hue="model",
            hue_order=MODEL_ORDER,
            style="detector_label",
            style_order=DETECTOR_LABEL_ORDER,
            ax=ax,
            alpha=0.8,
        )
        _clean_legend(ax)
        _compact_legend(ax)
    else:
        for model, g in p.groupby("model"):
            ax.scatter(g["detector_best_f1"], g["delta_acc_pp"], label=model, alpha=0.8)
        ax.legend()
    ax.set_xlabel("Best Detector F1")
    ax.set_ylabel("Delta Accuracy (pp)")
    _set_unit_interval(ax, "x")
    ax.set_title("Detector F1 vs Correction Gain")
    savefig_both(fig, plot_dir, "fig_f1_vs_delta_scatter")
    close_fig(fig)

    # 4) TP/FP tradeoff.
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    if sns is not None:
        sns.scatterplot(
            data=run_df,
            x="tp_correction_rate_pct",
            y="fp_preservation_rate_pct",
            hue="detector_label",
            hue_order=DETECTOR_LABEL_ORDER,
            style="model",
            style_order=MODEL_ORDER,
            size="delta_acc_pp",
            ax=ax,
            alpha=0.85,
        )
        _clean_legend(ax)
        _compact_legend(ax)
    else:
        for det, g in run_df.groupby("detector_label"):
            ax.scatter(g["tp_correction_rate_pct"], g["fp_preservation_rate_pct"], label=det, alpha=0.7)
        ax.legend()
    ax.set_xlabel("TP Correction Rate (%)")
    ax.set_ylabel("FP Preservation Rate (%)")
    ax.set_title("TP/FP Tradeoff in Detector-Guided Correction")
    savefig_both(fig, plot_dir, "fig_tp_fp_tradeoff")
    close_fig(fig)


def draw_probe_plots(
    probe_layer_df: pd.DataFrame,
    probe_best_df: pd.DataFrame,
    probe_link_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    plot_dir = out_dir / "plots"
    apply_plot_style()
    probe_layer_df = _add_display_labels(_order_model_col(probe_layer_df))
    probe_best_df = _add_display_labels(_order_model_col(probe_best_df))
    probe_link_df = _add_display_labels(_order_model_col(probe_link_df))

    task_order = ["gt_probe", "output_probe"]

    # 1) Layerwise curves split by probe target task.
    for task in task_order:
        fig, axes = _subplots_for_models()
        for j, model in enumerate(MODEL_ORDER):
            ax = axes[j]
            sub = probe_layer_df[(probe_layer_df["task"] == task) & (probe_layer_df["model"] == model)]
            if sub.empty:
                ax.set_axis_off()
                continue
            if sns is not None:
                sns.lineplot(
                    data=sub,
                    x="layer",
                    y="f1",
                    hue="architecture_label",
                    hue_order=PROBE_ARCH_LABEL_ORDER,
                    estimator="mean",
                    errorbar=("ci", 95),
                    ax=ax,
                )
                _clean_legend(ax)
                if j > 0:
                    leg = ax.get_legend()
                    if leg is not None:
                        leg.remove()
            else:
                for arch, g in sub.groupby("architecture_label"):
                    g2 = g.groupby("layer", as_index=False)["f1"].mean()
                    ax.plot(g2["layer"], g2["f1"], label=arch)
                if j > 0:
                    leg = ax.get_legend()
                    if leg is not None:
                        leg.remove()
            ax.set_title(f"{model} | {task}")
            ax.set_xlabel("Layer")
            _set_unit_interval(ax, "y")
            if j == 0:
                ax.set_ylabel("Probe F1")
            else:
                ax.set_ylabel("")
        savefig_both(fig, plot_dir, f"fig_probe_layerwise_curves_{task}")
        close_fig(fig)

    # 1b) Layerwise curves split by probe target task and dataset.
    for task in task_order:
        for dataset in DATASET_ORDER:
            dataset_label = DATASET_LABELS.get(dataset, dataset)
            fig, axes = _subplots_for_models()
            for j, model in enumerate(MODEL_ORDER):
                ax = axes[j]
                sub = probe_layer_df[
                    (probe_layer_df["task"] == task)
                    & (probe_layer_df["model"] == model)
                    & (probe_layer_df["dataset"] == dataset)
                ]
                if sub.empty:
                    ax.set_axis_off()
                    continue
                if sns is not None:
                    sns.lineplot(
                        data=sub,
                        x="layer",
                        y="f1",
                        hue="architecture_label",
                        hue_order=PROBE_ARCH_LABEL_ORDER,
                        estimator="mean",
                        errorbar=("ci", 95),
                        ax=ax,
                    )
                    _clean_legend(ax)
                    if j > 0:
                        leg = ax.get_legend()
                        if leg is not None:
                            leg.remove()
                else:
                    for arch, g in sub.groupby("architecture_label"):
                        g2 = g.groupby("layer", as_index=False)["f1"].mean()
                        ax.plot(g2["layer"], g2["f1"], label=arch)
                    if j > 0:
                        leg = ax.get_legend()
                        if leg is not None:
                            leg.remove()
                ax.set_title(f"{model} | {task} | {dataset_label}")
                ax.set_xlabel("Layer")
                _set_unit_interval(ax, "y")
                if j == 0:
                    ax.set_ylabel("Probe F1")
                else:
                    ax.set_ylabel("")
            savefig_both(fig, plot_dir, f"fig_probe_layerwise_curves_{task}__{dataset}")
            close_fig(fig)

    # 2) Best F1 bars split by probe target task.
    for task in task_order:
        fig, axes = _subplots_for_models()
        for j, model in enumerate(MODEL_ORDER):
            ax = axes[j]
            sub = probe_best_df[(probe_best_df["model"] == model) & (probe_best_df["task"] == task)]
            if sns is not None:
                sns.barplot(
                    data=sub,
                    x="architecture_label",
                    y="best_f1",
                    order=PROBE_ARCH_LABEL_ORDER,
                    errorbar=("ci", 95),
                    ax=ax,
                )
            else:
                means = sub.groupby("architecture_label")["best_f1"].mean().reindex(PROBE_ARCH_LABEL_ORDER)
                ax.bar(means.index, means.values)
            ax.set_title(f"{model} | {task}")
            ax.set_xlabel("Probe Architecture")
            _set_unit_interval(ax, "y")
            if j == 0:
                ax.set_ylabel("Best-Layer F1")
            else:
                ax.set_ylabel("")
        savefig_both(fig, plot_dir, f"fig_probe_best_f1_bars_{task}")
        savefig_both(fig, plot_dir, f"fig_probe_best_acc_bars_{task}")
        close_fig(fig)

    # 2b) Best F1 bars split by probe target task and dataset.
    for task in task_order:
        for dataset in DATASET_ORDER:
            dataset_label = DATASET_LABELS.get(dataset, dataset)
            fig, axes = _subplots_for_models()
            for j, model in enumerate(MODEL_ORDER):
                ax = axes[j]
                sub = probe_best_df[
                    (probe_best_df["model"] == model)
                    & (probe_best_df["task"] == task)
                    & (probe_best_df["dataset"] == dataset)
                ]
                if sns is not None:
                    sns.barplot(
                        data=sub,
                        x="architecture_label",
                        y="best_f1",
                        order=PROBE_ARCH_LABEL_ORDER,
                        errorbar=("ci", 95),
                        ax=ax,
                    )
                else:
                    means = sub.groupby("architecture_label")["best_f1"].mean().reindex(PROBE_ARCH_LABEL_ORDER)
                    ax.bar(means.index, means.values)
                ax.set_title(f"{model} | {task} | {dataset_label}")
                ax.set_xlabel("Probe Architecture")
                _set_unit_interval(ax, "y")
                if j == 0:
                    ax.set_ylabel("Best-Layer F1")
                else:
                    ax.set_ylabel("")
            savefig_both(fig, plot_dir, f"fig_probe_best_f1_bars_{task}__{dataset}")
            savefig_both(fig, plot_dir, f"fig_probe_best_acc_bars_{task}__{dataset}")
            close_fig(fig)

    # 3) GT - output heatmap.
    gt = probe_best_df[probe_best_df["task"] == "gt_probe"]
    out = probe_best_df[probe_best_df["task"] == "output_probe"]
    merged = gt.merge(
        out,
        on=["seed", "model", "dataset", "architecture"],
        suffixes=("_gt", "_out"),
        how="inner",
    )
    merged["gap"] = merged["best_f1_gt"] - merged["best_f1_out"]
    hm = (
        _add_display_labels(merged)
        .groupby(["model", "architecture_label", "dataset_label"], as_index=False)["gap"]
        .mean()
        .assign(row=lambda d: d["model"].astype(str) + " | " + d["architecture_label"].astype(str))
        .pivot(index="row", columns="dataset_label", values="gap")
    )
    desired_rows = [f"{m} | {a}" for m in MODEL_ORDER for a in PROBE_ARCH_LABEL_ORDER]
    hm = hm.reindex(index=[r for r in desired_rows if r in hm.index], columns=DATASET_LABEL_ORDER)
    if sns is not None:
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        sns.heatmap(hm, annot=True, fmt=".3f", cmap="coolwarm", center=0.0, ax=ax)
        ax.set_title("Best F1 Gap: gt_probe - output_probe")
        savefig_both(fig, plot_dir, "fig_probe_gt_minus_output_heatmap")
        close_fig(fig)

    # 4) Best-F1 layer index distribution split by probe target task.
    for task in task_order:
        fig, axes = _subplots_for_models()
        for j, model in enumerate(MODEL_ORDER):
            ax = axes[j]
            sub = probe_best_df[(probe_best_df["model"] == model) & (probe_best_df["task"] == task)]
            if sns is not None:
                sns.boxplot(
                    data=sub,
                    x="architecture_label",
                    y="best_layer",
                    order=PROBE_ARCH_LABEL_ORDER,
                    ax=ax,
                )
            else:
                for arch, g in sub.groupby("architecture_label"):
                    ax.scatter([arch] * len(g), g["best_layer"], alpha=0.6)
            ax.set_title(f"{model} | {task}")
            if j == 0:
                ax.set_ylabel("Best-F1 Layer Index")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("Probe Architecture")
        savefig_both(fig, plot_dir, f"fig_probe_best_layer_index_distribution_{task}")
        close_fig(fig)

    # 4b) Best-F1 layer index distribution split by probe target task and dataset.
    for task in task_order:
        for dataset in DATASET_ORDER:
            dataset_label = DATASET_LABELS.get(dataset, dataset)
            fig, axes = _subplots_for_models()
            for j, model in enumerate(MODEL_ORDER):
                ax = axes[j]
                sub = probe_best_df[
                    (probe_best_df["model"] == model)
                    & (probe_best_df["task"] == task)
                    & (probe_best_df["dataset"] == dataset)
                ]
                if sns is not None:
                    sns.boxplot(
                        data=sub,
                        x="architecture_label",
                        y="best_layer",
                        order=PROBE_ARCH_LABEL_ORDER,
                        ax=ax,
                    )
                else:
                    for arch, g in sub.groupby("architecture_label"):
                        ax.scatter([arch] * len(g), g["best_layer"], alpha=0.6)
                ax.set_title(f"{model} | {task} | {dataset_label}")
                if j == 0:
                    ax.set_ylabel("Best-F1 Layer Index")
                else:
                    ax.set_ylabel("")
                ax.set_xlabel("Probe Architecture")
            savefig_both(fig, plot_dir, f"fig_probe_best_layer_index_distribution_{task}__{dataset}")
            close_fig(fig)

    # 5) Probe vs correction scatter (two panels).
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    x1 = "task_mean_best_f1_output_probe"
    x2 = "gt_minus_output_best_f1"
    y = "correction_mean_delta_pp"

    sub = probe_link_df.dropna(subset=[x1, x2, y])
    if sns is not None:
        sns.scatterplot(
            data=sub,
            x=x1,
            y=y,
            hue="model",
            hue_order=MODEL_ORDER,
            style="dataset_label",
            style_order=DATASET_LABEL_ORDER,
            ax=axes[0],
            alpha=0.85,
        )
        _clean_legend(axes[0])
        sns.scatterplot(
            data=sub,
            x=x2,
            y=y,
            hue="model",
            hue_order=MODEL_ORDER,
            style="dataset_label",
            style_order=DATASET_LABEL_ORDER,
            ax=axes[1],
            alpha=0.85,
        )
        _clean_legend(axes[1])
    else:
        for model, g in sub.groupby("model"):
            axes[0].scatter(g[x1], g[y], label=model, alpha=0.8)
            axes[1].scatter(g[x2], g[y], label=model, alpha=0.8)
        axes[0].legend()
        axes[1].legend()
    axes[0].set_title("Output-Probe Best F1 vs Gain")
    axes[0].set_xlabel("Mean Best F1 (output_probe)")
    axes[0].set_ylabel("Mean Correction Delta (pp)")
    _set_unit_interval(axes[0], "x")
    axes[1].set_title("(gt-output) Best F1 Gap vs Gain")
    axes[1].set_xlabel("Mean Best F1 Gap")
    axes[1].set_ylabel("")
    savefig_both(fig, plot_dir, "fig_probe_vs_correction_scatter")
    close_fig(fig)


def draw_error_detector_probe_plots(det_layer_df: pd.DataFrame, out_dir: Path) -> None:
    """Draw explicit error-detector probing figures."""
    if det_layer_df.empty:
        return

    plot_dir = out_dir / "plots"
    apply_plot_style()
    det_layer_df = _add_display_labels(_order_model_col(det_layer_df))

    # 1) Layerwise F1 by detector (explicit probing figure).
    fig, axes = _subplots_for_models()
    for j, model in enumerate(MODEL_ORDER):
        ax = axes[j]
        sub = det_layer_df[det_layer_df["model"] == model]
        if sub.empty:
            ax.set_axis_off()
            continue
        if sns is not None:
            sns.lineplot(
                data=sub,
                x="layer",
                y="f1",
                hue="detector_label",
                hue_order=DETECTOR_LABEL_ORDER,
                estimator="mean",
                errorbar=("ci", 95),
                ax=ax,
            )
            _clean_legend(ax)
            if j > 0:
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()
        else:
            for det, g in sub.groupby("detector_label"):
                g2 = g.groupby("layer", as_index=False)["f1"].mean()
                ax.plot(g2["layer"], g2["f1"], label=det)
            if j > 0:
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()
        ax.set_title(model)
        ax.set_xlabel("Layer")
        _set_unit_interval(ax, "y")
        if j == 0:
            ax.set_ylabel("Error Detector F1")
        else:
            ax.set_ylabel("")
    savefig_both(fig, plot_dir, "fig_error_detector_probe_layerwise_f1")
    close_fig(fig)

    # 1b) Layerwise F1 by detector split by dataset.
    for dataset in DATASET_ORDER:
        dataset_label = DATASET_LABELS.get(dataset, dataset)
        fig, axes = _subplots_for_models()
        for j, model in enumerate(MODEL_ORDER):
            ax = axes[j]
            sub = det_layer_df[(det_layer_df["model"] == model) & (det_layer_df["dataset"] == dataset)]
            if sub.empty:
                ax.set_axis_off()
                continue
            if sns is not None:
                sns.lineplot(
                    data=sub,
                    x="layer",
                    y="f1",
                    hue="detector_label",
                    hue_order=DETECTOR_LABEL_ORDER,
                    estimator="mean",
                    errorbar=("ci", 95),
                    ax=ax,
                )
                _clean_legend(ax)
                if j > 0:
                    leg = ax.get_legend()
                    if leg is not None:
                        leg.remove()
            else:
                for det, g in sub.groupby("detector_label"):
                    g2 = g.groupby("layer", as_index=False)["f1"].mean()
                    ax.plot(g2["layer"], g2["f1"], label=det)
                if j > 0:
                    leg = ax.get_legend()
                    if leg is not None:
                        leg.remove()
            ax.set_title(f"{model} | {dataset_label}")
            ax.set_xlabel("Layer")
            _set_unit_interval(ax, "y")
            if j == 0:
                ax.set_ylabel("Error Detector F1")
            else:
                ax.set_ylabel("")
        savefig_both(fig, plot_dir, f"fig_error_detector_probe_layerwise_f1__{dataset}")
        close_fig(fig)

    # 2) Best-layer F1 summary bars per model.
    best_rows = []
    for (seed, model, dataset, detector), g in det_layer_df.groupby(
        ["seed", "model", "dataset", "detector"], dropna=False
    ):
        if g.empty:
            continue
        top = g.sort_values(["f1", "layer"], ascending=[False, True]).iloc[0]
        best_rows.append(
            {
                "seed": seed,
                "model": model,
                "dataset": dataset,
                "detector": detector,
                "best_f1": float(top["f1"]),
                "best_layer": int(top["layer"]),
            }
        )
    best_df = pd.DataFrame(best_rows)
    if best_df.empty:
        return
    best_df = _add_display_labels(best_df)

    fig, axes = _subplots_for_models()
    for j, model in enumerate(MODEL_ORDER):
        ax = axes[j]
        sub = best_df[best_df["model"] == model]
        if sub.empty:
            ax.set_axis_off()
            continue
        if sns is not None:
            sns.barplot(
                data=sub,
                x="detector_label",
                y="best_f1",
                hue="dataset_label",
                order=DETECTOR_LABEL_ORDER,
                hue_order=DATASET_LABEL_ORDER,
                errorbar=("ci", 95),
                ax=ax,
            )
            _clean_legend(ax)
            if j > 0:
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()
        else:
            m = sub.groupby(["detector_label", "dataset_label"])["best_f1"].mean().unstack()
            m = m.reindex(index=DETECTOR_LABEL_ORDER, columns=DATASET_LABEL_ORDER)
            m.plot(kind="bar", ax=ax)
            if j > 0:
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()
        ax.set_title(model)
        ax.set_xlabel("Error Detector")
        _set_unit_interval(ax, "y")
        if j == 0:
            ax.set_ylabel("Best-Layer F1")
        else:
            ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=25)
    savefig_both(fig, plot_dir, "fig_error_detector_probe_best_f1_bars")
    close_fig(fig)

    # 2b) Best-layer F1 summary bars per model split by dataset.
    for dataset in DATASET_ORDER:
        dataset_label = DATASET_LABELS.get(dataset, dataset)
        fig, axes = _subplots_for_models()
        for j, model in enumerate(MODEL_ORDER):
            ax = axes[j]
            sub = best_df[(best_df["model"] == model) & (best_df["dataset"] == dataset)]
            if sub.empty:
                ax.set_axis_off()
                continue
            if sns is not None:
                sns.barplot(
                    data=sub,
                    x="detector_label",
                    y="best_f1",
                    order=DETECTOR_LABEL_ORDER,
                    errorbar=("ci", 95),
                    ax=ax,
                )
            else:
                means = sub.groupby("detector_label")["best_f1"].mean().reindex(DETECTOR_LABEL_ORDER)
                ax.bar(means.index, means.values)
            ax.set_title(f"{model} | {dataset_label}")
            ax.set_xlabel("Error Detector")
            _set_unit_interval(ax, "y")
            if j == 0:
                ax.set_ylabel("Best-Layer F1")
            else:
                ax.set_ylabel("")
            ax.tick_params(axis="x", rotation=25)
        savefig_both(fig, plot_dir, f"fig_error_detector_probe_best_f1_bars__{dataset}")
        close_fig(fig)


def compute_probe_gt_vs_output_tests(
    probe_best_df: pd.DataFrame,
    draws: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: List[dict] = []
    for scope_name, sub in [
        ("overall", probe_best_df),
        *[(f"model={m}", probe_best_df[probe_best_df["model"] == m]) for m in MODEL_ORDER],
    ]:
        for arch in ["all", *PROBE_ARCH_ORDER]:
            sub_arch = sub if arch == "all" else sub[sub["architecture"] == arch]
            gt = sub_arch[sub_arch["task"] == "gt_probe"]
            out = sub_arch[sub_arch["task"] == "output_probe"]
            pair = gt.merge(
                out,
                on=["seed", "model", "dataset", "architecture"],
                suffixes=("_gt", "_out"),
                how="inner",
            )
            x = pair["best_f1_gt"].to_numpy(dtype=float)
            y = pair["best_f1_out"].to_numpy(dtype=float)
            obs, p_perm = paired_permutation_test(x, y, draws=draws, rng=rng)
            diff = x - y
            wins = int(np.sum(diff > 0))
            losses = int(np.sum(diff < 0))
            ties = int(np.sum(diff == 0))
            rows.append(
                {
                    "scope": scope_name,
                    "architecture": arch,
                    "n": int(len(pair)),
                    "mean_diff_gt_minus_output_f1": obs,
                    "perm_p": p_perm,
                    "wins_gt": wins,
                    "wins_output": losses,
                    "ties": ties,
                    "sign_p": sign_test(wins, losses),
                }
            )

    out = pd.DataFrame(rows)
    out["perm_q_bh"] = benjamini_hochberg(out["perm_p"].tolist())
    return out


def build_stats_with_fdr(
    run_df: pd.DataFrame,
    pair_detector_df: pd.DataFrame,
    pair_model_df: pd.DataFrame,
    pair_dataset_df: pd.DataFrame,
    probe_gt_output_df: pd.DataFrame,
    corr_results: Dict[str, dict],
) -> dict:
    stats = {
        "families": {
            "detector_pair_delta": pair_detector_df[
                ["left", "right", "delta_acc_pp_perm_p", "delta_acc_pp_perm_q_bh"]
            ].to_dict(orient="records")
            if not pair_detector_df.empty
            else [],
            "detector_pair_combined": pair_detector_df[
                ["left", "right", "combined_effectiveness_pct_perm_p", "combined_effectiveness_pct_perm_q_bh"]
            ].to_dict(orient="records")
            if not pair_detector_df.empty
            else [],
            "model_pair_delta": pair_model_df[
                ["left", "right", "delta_acc_pp_perm_p", "delta_acc_pp_perm_q_bh"]
            ].to_dict(orient="records")
            if not pair_model_df.empty
            else [],
            "dataset_pair_delta": pair_dataset_df[
                ["left", "right", "delta_acc_pp_perm_p", "delta_acc_pp_perm_q_bh"]
            ].to_dict(orient="records")
            if not pair_dataset_df.empty
            else [],
            "probe_gt_vs_output": probe_gt_output_df[
                ["scope", "architecture", "perm_p", "perm_q_bh"]
            ].to_dict(orient="records")
            if not probe_gt_output_df.empty
            else [],
        },
        "correlations": corr_results,
    }
    return stats


def write_outputs(
    out_dir: Path,
    run_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    baseline_summary_df: pd.DataFrame,
    summary_mdd_df: pd.DataFrame,
    summary_global_df: pd.DataFrame,
    pair_detector_df: pd.DataFrame,
    pair_model_df: pd.DataFrame,
    pair_dataset_df: pd.DataFrame,
    probe_layer_df: pd.DataFrame,
    probe_best_df: pd.DataFrame,
    probe_gt_output_df: pd.DataFrame,
    probe_link_df: pd.DataFrame,
    det_layer_df: pd.DataFrame,
    epoch_df: pd.DataFrame,
    stats_json: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    run_df.to_csv(out_dir / "run_level_metrics.csv", index=False)
    baseline_df.to_csv(out_dir / "baseline_comparison.csv", index=False)
    baseline_summary_df.to_csv(out_dir / "baseline_summary.csv", index=False)
    summary_mdd_df.to_csv(out_dir / "summary_by_model_dataset_detector.csv", index=False)
    summary_global_df.to_csv(out_dir / "global_detector_summary.csv", index=False)
    pair_detector_df.to_csv(out_dir / "pairwise_detector_tests.csv", index=False)
    pair_model_df.to_csv(out_dir / "model_pair_tests.csv", index=False)
    pair_dataset_df.to_csv(out_dir / "dataset_pair_tests.csv", index=False)
    probe_layer_df.to_csv(out_dir / "probe_layerwise_metrics.csv", index=False)
    probe_best_df.to_csv(out_dir / "probe_best_layer_summary.csv", index=False)
    probe_gt_output_df.to_csv(out_dir / "probe_gt_vs_output_tests.csv", index=False)
    probe_link_df.to_csv(out_dir / "probe_to_correction_links.csv", index=False)
    det_layer_df.to_csv(out_dir / "detector_layerwise_metrics.csv", index=False)
    epoch_df.to_csv(out_dir / "epoch_2k_vs_10k_appendix.csv", index=False)

    with (out_dir / "stats_with_fdr.json").open("w") as f:
        json.dump(stats_json, f, indent=2)


def build_quick_summary_json(
    run_df: pd.DataFrame,
    probe_layer_df: pd.DataFrame,
    probe_best_df: pd.DataFrame,
    corr_results: dict,
    out_dir: Path,
) -> None:
    summary = {
        "n_correction_runs": int(len(run_df)),
        "n_unique_seeds": int(run_df["seed"].nunique()) if not run_df.empty else 0,
        "n_probe_layer_rows": int(len(probe_layer_df)),
        "n_probe_best_rows": int(len(probe_best_df)),
        "overall_delta_acc_pp_mean": float(run_df["delta_acc_pp"].mean()) if not run_df.empty else np.nan,
        "overall_delta_acc_pp_sd": float(run_df["delta_acc_pp"].std(ddof=1)) if len(run_df) > 1 else np.nan,
        "corr_f1_delta": corr_results.get("detector_f1_vs_delta", {}),
        "corr_probe_output_f1_vs_delta": corr_results.get("probe_output_bestf1_vs_delta", {}),
        "corr_probe_f1_gap_vs_delta": corr_results.get("probe_f1_gap_vs_delta", {}),
    }
    with (out_dir / "summary_snapshot.json").open("w") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    selected_datasets = resolve_datasets(args.datasets, default=DEFAULT_ANALYSIS_DATASETS)
    configure_selected_datasets(selected_datasets)

    out_dir = Path(args.out_dir)
    seed_result_dirs = resolve_seed_result_dirs(args.seed_results_glob)
    if not seed_result_dirs:
        raise RuntimeError("No seed result directories found. Check --seed_results_glob.")

    run_df = parse_correction_runs(seed_result_dirs)
    if run_df.empty:
        raise RuntimeError("No correction result files parsed. Check --seed_results_glob.")

    # ---- Baseline parsing & merge ----
    baseline_df = parse_baseline_runs(seed_result_dirs)
    if baseline_df.empty:
        raise RuntimeError("No baseline result files parsed. Check seed result directories.")

    # Pivot naive accuracy-after onto run_df (keyed on seed, model, dataset; constant across detectors).
    naive_df = baseline_df.loc[baseline_df["baseline_type"] == "naive_baseline"].copy()
    naive_consistency = naive_df.groupby(["seed", "model", "dataset"], as_index=False).agg(
        n_after=("bl_accuracy_after", "nunique"),
        n_delta=("bl_delta_acc_pp", "nunique"),
    )
    bad_naive = naive_consistency[(naive_consistency["n_after"] > 1) | (naive_consistency["n_delta"] > 1)]
    if not bad_naive.empty:
        raise RuntimeError(
            "Naive baseline is inconsistent across detectors for at least one "
            "(seed, model, dataset) group. This should be detector-independent."
        )
    naive_pivot = (
        naive_df.groupby(["seed", "model", "dataset"], as_index=False)
        .agg(
            naive_acc_after=("bl_accuracy_after", "mean"),
            naive_delta_pp=("bl_delta_acc_pp", "mean"),
        )
    )
    run_df = run_df.merge(naive_pivot, on=["seed", "model", "dataset"], how="left")

    # Pivot random-K accuracy-after onto run_df (keyed on seed, model, dataset, detector).
    randomk_df = baseline_df.loc[baseline_df["baseline_type"] == "random_k"].copy()
    randomk_cardinality = (
        randomk_df.groupby(["seed", "model", "dataset", "detector"], as_index=False).size()
    )
    bad_randomk = randomk_cardinality[randomk_cardinality["size"] != 1]
    if not bad_randomk.empty:
        raise RuntimeError(
            "Expected exactly one random-K baseline row per "
            "(seed, model, dataset, detector)."
        )
    randomk_pivot = randomk_df.rename(columns={
        "bl_accuracy_after": "randomk_acc_after",
        "bl_delta_acc_pp": "randomk_delta_pp",
    })[["seed", "model", "dataset", "detector", "randomk_acc_after", "randomk_delta_pp",
        "randomk_k", "randomk_intervention_rate"]]
    run_df = run_df.merge(randomk_pivot, on=["seed", "model", "dataset", "detector"], how="left")

    # Build a model×dataset baseline summary (averaging over seeds and detectors).
    baseline_summary_df = (
        run_df.groupby(["model", "dataset"], as_index=False)
        .agg(
            acc_before_mean=("accuracy_before", "mean"),
            naive_acc_after_mean=("naive_acc_after", "mean"),
            naive_delta_pp_mean=("naive_delta_pp", "mean"),
            randomk_acc_after_mean=("randomk_acc_after", "mean"),
            randomk_delta_pp_mean=("randomk_delta_pp", "mean"),
            ours_acc_after_mean=("accuracy_after", "mean"),
            ours_delta_pp_mean=("delta_acc_pp", "mean"),
        )
    )
    # Convert accuracy columns to percentages for readability.
    for col in ["acc_before_mean", "naive_acc_after_mean", "randomk_acc_after_mean", "ours_acc_after_mean"]:
        baseline_summary_df[col] = (baseline_summary_df[col] * 100.0).round(2)
    for col in ["naive_delta_pp_mean", "randomk_delta_pp_mean", "ours_delta_pp_mean"]:
        baseline_summary_df[col] = baseline_summary_df[col].round(2)

    probe_layer_df, probe_best_df = parse_probe_metadata(seed_result_dirs)
    if probe_layer_df.empty or probe_best_df.empty:
        raise RuntimeError("Probe metadata parsing failed. No probe files detected.")

    det_layer_df = parse_detector_layer_metadata(seed_result_dirs)
    if det_layer_df.empty:
        raise RuntimeError("Detector metadata parsing failed. No detector metadata files detected.")
    run_df = attach_detector_f1(run_df, det_layer_df)

    # Summaries.
    summary_mdd_df = summarize_with_ci(
        run_df,
        group_cols=["model", "dataset", "detector"],
        metric_cols=[
            "tp_correction_rate_pct",
            "fp_preservation_rate_pct",
            "combined_effectiveness_pct",
            "delta_acc_pp",
            "net_gain",
        ],
        n_boot=args.bootstrap_samples,
        rng=rng,
    )

    summary_global_df = summarize_with_ci(
        run_df,
        group_cols=["detector"],
        metric_cols=[
            "tp_correction_rate_pct",
            "fp_preservation_rate_pct",
            "combined_effectiveness_pct",
            "delta_acc_pp",
            "net_gain",
        ],
        n_boot=args.bootstrap_samples,
        rng=rng,
    )

    # Pairwise tests.
    pair_detector_df = run_pairwise_tests(
        run_df,
        category_col="detector",
        unit_cols=["seed", "model", "dataset"],
        metric_cols=["delta_acc_pp", "combined_effectiveness_pct"],
        draws=args.perm_samples,
        rng=rng,
        family_name="detector_pair",
    )

    pair_model_df = run_pairwise_tests(
        run_df,
        category_col="model",
        unit_cols=["seed", "dataset", "detector"],
        metric_cols=["delta_acc_pp", "combined_effectiveness_pct"],
        draws=args.perm_samples,
        rng=rng,
        family_name="model_pair",
    )

    pair_dataset_df = run_pairwise_tests(
        run_df,
        category_col="dataset",
        unit_cols=["seed", "model", "detector"],
        metric_cols=["delta_acc_pp", "combined_effectiveness_pct"],
        draws=args.perm_samples,
        rng=rng,
        family_name="dataset_pair",
    )

    probe_gt_output_df = compute_probe_gt_vs_output_tests(
        probe_best_df,
        draws=args.perm_samples,
        rng=rng,
    )

    probe_link_df = build_probe_to_correction_links(run_df, probe_best_df)

    # Correlations.
    corr_f1 = spearman_with_permutation(
        run_df["detector_best_f1"].to_numpy(dtype=float),
        run_df["delta_acc_pp"].to_numpy(dtype=float),
        draws=args.perm_samples,
        rng=rng,
    )
    corr_probe_output = spearman_with_permutation(
        probe_link_df.get("task_mean_best_f1_output_probe", pd.Series(dtype=float)).to_numpy(dtype=float),
        probe_link_df.get("correction_mean_delta_pp", pd.Series(dtype=float)).to_numpy(dtype=float),
        draws=args.perm_samples,
        rng=rng,
    )
    corr_probe_gap = spearman_with_permutation(
        probe_link_df.get("gt_minus_output_best_f1", pd.Series(dtype=float)).to_numpy(dtype=float),
        probe_link_df.get("correction_mean_delta_pp", pd.Series(dtype=float)).to_numpy(dtype=float),
        draws=args.perm_samples,
        rng=rng,
    )

    corr_results = {
        "detector_f1_vs_delta": {
            "rho": corr_f1[0],
            "perm_p": corr_f1[1],
            "n": corr_f1[2],
        },
        "probe_output_bestf1_vs_delta": {
            "rho": corr_probe_output[0],
            "perm_p": corr_probe_output[1],
            "n": corr_probe_output[2],
        },
        "probe_f1_gap_vs_delta": {
            "rho": corr_probe_gap[0],
            "perm_p": corr_probe_gap[1],
            "n": corr_probe_gap[2],
        },
    }

    epoch_df = parse_epoch_comparison(args.epoch2k_dir, args.epoch10k_dir)

    stats_json = build_stats_with_fdr(
        run_df=run_df,
        pair_detector_df=pair_detector_df,
        pair_model_df=pair_model_df,
        pair_dataset_df=pair_dataset_df,
        probe_gt_output_df=probe_gt_output_df,
        corr_results=corr_results,
    )

    write_outputs(
        out_dir=out_dir,
        run_df=run_df,
        baseline_df=baseline_df,
        baseline_summary_df=baseline_summary_df,
        summary_mdd_df=summary_mdd_df,
        summary_global_df=summary_global_df,
        pair_detector_df=pair_detector_df,
        pair_model_df=pair_model_df,
        pair_dataset_df=pair_dataset_df,
        probe_layer_df=probe_layer_df,
        probe_best_df=probe_best_df,
        probe_gt_output_df=probe_gt_output_df,
        probe_link_df=probe_link_df,
        det_layer_df=det_layer_df,
        epoch_df=epoch_df,
        stats_json=stats_json,
    )

    draw_detector_plots(
        run_df=run_df,
        summary_global_df=summary_global_df,
        summary_mdd_df=summary_mdd_df,
        out_dir=out_dir,
    )
    draw_probe_plots(
        probe_layer_df=probe_layer_df,
        probe_best_df=probe_best_df,
        probe_link_df=probe_link_df,
        out_dir=out_dir,
    )
    draw_error_detector_probe_plots(det_layer_df, out_dir=out_dir)

    build_quick_summary_json(
        run_df=run_df,
        probe_layer_df=probe_layer_df,
        probe_best_df=probe_best_df,
        corr_results=corr_results,
        out_dir=out_dir,
    )

    # Validation checks requested in plan.
    expected_runs = len(seed_result_dirs) * len(MODEL_ORDER) * len(DATASET_ORDER) * len(DETECTOR_ORDER)
    expected_probe_summaries = (
        len(seed_result_dirs) * len(MODEL_ORDER) * len(DATASET_ORDER) * len(PROBE_ARCH_ORDER) * 2
    )

    assert len(run_df) == expected_runs, f"Expected {expected_runs} correction rows, got {len(run_df)}"
    assert len(baseline_df) == 2 * expected_runs, (
        f"Expected {2 * expected_runs} baseline rows ({expected_runs} naive + {expected_runs} random-K), "
        f"got {len(baseline_df)}"
    )
    n_naive = (baseline_df["baseline_type"] == "naive_baseline").sum()
    n_randomk = (baseline_df["baseline_type"] == "random_k").sum()
    assert n_naive == expected_runs, f"Expected {expected_runs} naive baseline rows, got {n_naive}"
    assert n_randomk == expected_runs, f"Expected {expected_runs} random-K baseline rows, got {n_randomk}"
    assert len(probe_best_df) == expected_probe_summaries, (
        f"Expected {expected_probe_summaries} probe summary rows, got {len(probe_best_df)}"
    )
    assert det_layer_df.groupby(["seed", "model", "dataset", "detector"]).ngroups == expected_runs, (
        "Detector metadata is missing one or more (seed, model, dataset, detector) groups."
    )
    assert run_df["naive_acc_after"].notna().all(), "Missing naive baseline data after merge"
    assert run_df["randomk_acc_after"].notna().all(), "Missing random-K baseline data after merge"
    assert run_df["detector_best_f1"].notna().all(), "Missing detector best-F1 values after metadata merge"

    print("Analysis build complete.")
    print(f"Output directory: {out_dir}")
    print(f"Datasets: {selected_datasets}")
    print("Generated key files:")
    for f in [
        "run_level_metrics.csv",
        "baseline_comparison.csv",
        "baseline_summary.csv",
        "summary_by_model_dataset_detector.csv",
        "global_detector_summary.csv",
        "pairwise_detector_tests.csv",
        "probe_layerwise_metrics.csv",
        "probe_best_layer_summary.csv",
        "probe_gt_vs_output_tests.csv",
        "probe_to_correction_links.csv",
        "stats_with_fdr.json",
        "epoch_2k_vs_10k_appendix.csv",
    ]:
        print(f" - {out_dir / f}")


if __name__ == "__main__":
    main()
