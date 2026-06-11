"""Paper-ready validation figures (spec §8)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau
from .metrics import cell_metric

# tercile colors matching the difficulty-band scheme (hard / medium / easy)
_BAND_COLORS = ["#9bb8d3", "#a9c4a0", "#e0a99b"]
_BAND_LABELS = ["hard", "medium", "easy"]


def _env_of(scope: str) -> str:
    return scope.rsplit("-L", 1)[0]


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


def plot_score_change_heatmap(full, mini, out_path: Path, metric: str = "pass_at_k",
                              relative: bool = False) -> None:
    """Heatmap of score change per (scope × system).

    Cells show mini − full (absolute, in metric points) or, if ``relative``,
    the percentage change (mini − full) / full × 100. Rows are scopes, columns
    are systems; diverging colormap centered at 0 (blue = mini lower, red = higher).
    """
    fc = cell_metric(full, metric).rename("full").reset_index()
    mc = cell_metric(mini, metric).rename("mini").reset_index()
    m = fc.merge(mc, on=["scope", "system"])
    if relative:
        m["delta"] = np.where(m["full"] > 0, (m["mini"] - m["full"]) / m["full"] * 100, np.nan)
        label, fmt, vmax = "% change in mean Pass@5", "{:.0f}", 50.0
        note = "(relative % explodes when the full-set base score is tiny — see absolute version)"
    else:
        m["delta"] = (m["mini"] - m["full"]) * 100  # in percentage points
        label, fmt, vmax = "Δ mean Pass@5 (points)", "{:.0f}", 25.0
        note = "protected envs = 0 (kept whole); large per-scope swings are small-sample noise"

    pivot = m.pivot(index="scope", columns="system", values="delta").sort_index()
    data = pivot.values

    fig, ax = plt.subplots(figsize=(1.4 * pivot.shape[1] + 3, 0.45 * pivot.shape[0] + 2))
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        fontsize=7, color="black")
    ax.set_title(f"Score change: mini − full ({'relative' if relative else 'absolute'})")
    ax.text(0.5, -0.18, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=7, style="italic", color="#555")
    fig.colorbar(im, ax=ax, label=label, shrink=0.8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_difficulty_distribution(stats, selected, out_path: Path,
                                 scope: str | None = None) -> None:
    """Difficulty histogram with tercile bands, full-mean vs kept-mean markers.

    Mirrors the stratified-selection intuition: items are colored by difficulty
    tercile (hard / medium / easy), and the kept-set mean is shown to land close
    to the full-set mean (score-preservation of the random-within-band sampler).
    """
    s = stats if scope is None else stats[stats["scope"] == scope]
    sel = selected if scope is None else selected[selected["scope"] == scope]
    diffs = s["difficulty"].values

    # tercile cut points on rank
    order = s["difficulty"].rank(method="first")
    n = len(s)
    band = np.floor((order - 1) / n * 3).astype(int).clip(0, 2)
    edges = [s["difficulty"][band == b].max() for b in range(2)]  # upper edge of bands 0,1

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, 1, 21)
    for b in range(3):
        ax.hist(s["difficulty"][band == b], bins=bins, color=_BAND_COLORS[b],
                alpha=0.85, label=_BAND_LABELS[b])
    for e in edges:
        ax.axvline(e, color="#d9694f", ls="--", lw=1)

    full_mean = float(diffs.mean())
    kept_mean = float(sel["difficulty"].mean()) if len(sel) else full_mean
    ax.axvline(full_mean, color="black", lw=1.5)
    ax.axvline(kept_mean, color="#d9694f", lw=1.5)
    ymax = ax.get_ylim()[1]
    ax.text(full_mean, ymax * 0.95, "full mean", fontsize=8, ha="left")
    ax.text(kept_mean, ymax * 0.88, "kept mean", fontsize=8, ha="left", color="#d9694f")

    ax.set_xlabel("difficulty $d_i$")
    ax.set_ylabel("count")
    ax.set_title(f"Difficulty distribution{'' if scope is None else f' — {scope}'} "
                 f"(full {full_mean:.3f} vs kept {kept_mean:.3f})")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tolerance_distribution(selected, out_path: Path, base_tol: float = 0.05) -> None:
    """Distribution of the per-environment size-aware 2-sigma tolerances actually used.

    For each kept environment: tol = max(base_tol, 2*sqrt(0.25 / n_kept_env)).
    """
    kept = (
        selected[["scope", "item_id"]].drop_duplicates()
        .assign(env=lambda d: d["scope"].map(_env_of))
        .groupby("env").size()
    )
    tols = np.maximum(base_tol, 2.0 * np.sqrt(0.25 / kept.values))
    order = np.argsort(tols)
    envs = kept.index.values[order]
    tvals = tols[order]
    nvals = kept.values[order]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(envs, tvals, color="#7a9cc6")
    ax.axhline(base_tol, color="gray", ls=":", label=f"floor {base_tol}")
    for bar, nk in zip(bars, nvals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"n={nk}", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("size-aware tolerance (2σ)")
    ax.set_title("Per-environment fidelity tolerance used")
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_strategy_comparison(comparison: dict, out_path: Path) -> None:
    """Grouped bars comparing selection strategies on fidelity metrics.

    ``comparison`` maps strategy name -> {"mean_env_delta": float,
    "max_env_delta": float, "inversions": int, "kendall_tau": float}.
    """
    strategies = list(comparison)
    metrics = [
        ("mean_env_delta", "mean |env Δ|"),
        ("max_env_delta", "max |env Δ|"),
        ("kendall_tau", "Kendall τ"),
    ]
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(strategies))
    colors = ["#5b8c5a", "#c0763f", "#8a6fb0", "#4a7fb5"]

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, strat in enumerate(strategies):
        vals = [comparison[strat][k] for k, _ in metrics]
        ax.bar(x + i * width, vals, width, label=strat, color=colors[i % len(colors)])
    ax.set_xticks(x + width * (len(strategies) - 1) / 2)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("value")
    ax.set_title("Selection-strategy comparison (lower Δ better; τ→1 better)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
