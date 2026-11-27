"""Shared dataset configuration for paper-analysis scripts."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Iterable, Sequence

SUPPORTED_DATASETS = [
    "diff_col_diff_shape",
    "diff_col_sing_shape",
    "sing_col_diff_shape",
    "sing_col_sing_shape",
    "countbench",
]

DEFAULT_ANALYSIS_DATASETS = SUPPORTED_DATASETS[:4]

DATASET_LABELS = {
    "diff_col_diff_shape": "DC-DS",
    "diff_col_sing_shape": "DC-SS",
    "sing_col_diff_shape": "SC-DS",
    "sing_col_sing_shape": "SC-SS",
    "countbench": "CountBench",
}


def resolve_datasets(
    requested: Sequence[str] | None,
    *,
    default: Sequence[str] | None = None,
) -> list[str]:
    """Validate requested datasets and return them in canonical order."""
    if requested is None:
        requested = default if default is not None else SUPPORTED_DATASETS
    requested_set = set(requested)
    invalid = sorted(requested_set - set(SUPPORTED_DATASETS))
    if invalid:
        raise ValueError(
            f"Unsupported dataset(s): {invalid}. Supported values: {SUPPORTED_DATASETS}"
        )
    return [name for name in SUPPORTED_DATASETS if name in requested_set]


def dataset_regex_fragment(datasets: Sequence[str]) -> str:
    return "|".join(sorted(datasets, key=len, reverse=True))


def default_seed_results_globs() -> list[str]:
    return [
        "scripts/probing_results_SEED_*",
        "probing_results_SEED_*",
        # original: "arithmetic-error-probing/probing_results_SEED_*",
    ]


def resolve_seed_result_dirs(seed_result_inputs: Sequence[str]) -> list[Path]:
    """Resolve directories from explicit paths and/or glob patterns."""
    resolved: list[Path] = []
    seen: set[str] = set()
    for entry in seed_result_inputs:
        matches = glob.glob(entry)
        if not matches and Path(entry).is_dir():
            matches = [entry]
        for match in sorted(matches):
            path = Path(match)
            if not path.is_dir():
                continue
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            resolved.append(path)
    resolved.sort(key=lambda p: p.name)
    return resolved


def discover_seed_result_dirs(search_roots: Iterable[Path]) -> list[Path]:
    """Search a small ordered set of roots for probing_results_SEED_* dirs."""
    resolved: list[Path] = []
    seen: set[str] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for path in sorted(root.glob("probing_results_SEED_*")):
            if not path.is_dir():
                continue
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            resolved.append(path)
    resolved.sort(key=lambda p: p.name)
    return resolved
