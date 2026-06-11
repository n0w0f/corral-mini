"""Paper-ready validation figures (spec §8)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau
from .metrics import cell_metric


def plot_cell_scatter(full, mini, out_path: Path, metric: str = "pass_at_k") -> None:
    """Scatter of mini cell metric vs full cell metric; should hug y=x."""
    fc = cell_metric(full, metric)
    mc = cell_metric(mini, metric)
    common = fc.index.intersection(mc.index)
    x, y = fc.reindex(common).values, mc.reindex(common).values
    tau = kendalltau(x, y).statistic if len(x) > 1 else 1.0
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(x, y, alpha=0.7)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel(f"Full {metric}")
    ax.set_ylabel(f"Mini {metric}")
    ax.set_title(f"Per-cell fidelity (Kendall tau={tau:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_delta_bars(full, mini, out_path: Path, metric: str = "pass_at_k",
                          tolerance: float = 0.05) -> None:
    """Per-environment mean |delta| bars with tolerance band."""
    fc = cell_metric(full, metric).rename("full").reset_index()
    mc = cell_metric(mini, metric).rename("mini").reset_index()
    m = fc.merge(mc, on=["scope", "system"])
    m["env"] = m["scope"].str.split("-L").str[0]
    m["abs_delta"] = (m["mini"] - m["full"]).abs()
    by_env = m.groupby("env")["abs_delta"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(by_env.index, by_env.values)
    ax.axhline(tolerance, color="r", ls="--", label=f"tolerance {tolerance}")
    ax.set_ylabel(f"Mean |delta {metric}|")
    ax.set_title("Per-environment score fidelity")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
