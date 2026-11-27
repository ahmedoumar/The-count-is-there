"""Shared plotting style helpers for paper analysis outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

try:
    import seaborn as sns
except Exception:  # pragma: no cover - seaborn optional
    sns = None


def apply_plot_style() -> None:
    """Apply consistent visual style across all generated figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    if sns is not None:
        sns.set_theme(style="whitegrid")


def savefig_both(fig: plt.Figure, out_dir: Path, stem: str, tight: bool = True) -> None:
    """Save a figure in both PDF and PNG formats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.pdf")
    #fig.savefig(out_dir / f"{stem}.png")


def close_fig(fig: Optional[plt.Figure]) -> None:
    if fig is not None:
        plt.close(fig)
