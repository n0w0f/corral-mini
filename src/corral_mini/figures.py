"""Paper-ready validation figures (spec §8).

Styling uses lamalab-org/lama-aesthetics (``get_style("main")``) — a compact,
Tufte-inspired publication theme. Figure sizes are set explicitly per plot.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau

import lama_aesthetics as la

from .metrics import cell_metric

la.get_style("main")

_SMALL_N = 5  # scopes with fewer kept items than this are flagged as noisy


def _env_of(scope: str) -> str:
    return scope.rsplit("-L", 1)[0]


def _size_aware_tol(n_kept: int, base_tol: float = 0.05) -> float:
    """2-sigma size-aware tolerance for a kept-sample of size n."""
    return max(base_tol, 2.0 * np.sqrt(0.25 / max(1, n_kept)))


def _save(fig, out_path: Path) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _cell_table(full, mini, metric: str):
    """Merged per-(scope, system) full vs mini metric table."""
    fc = cell_metric(full, metric).rename("full").reset_index()
    mc = cell_metric(mini, metric).rename("mini").reset_index()
    return fc.merge(mc, on=["scope", "system"])


def plot_score_delta_bars_seeded(full, minis: list, out_path: Path,
                                 metric: str = "pass_at_k", tolerance: float = 0.05) -> None:
    """Seed-averaged per-environment mean |delta| with error bars (±1 std across
    seeds), each env against its own size-aware tolerance.

    ``minis`` is a list of mini per-trial DataFrames, one per seed.
    """
    per_env_runs: dict[str, list[float]] = {}
    kept_counts: dict[str, list[int]] = {}
    for mini in minis:
        m = _cell_table(full, mini, metric)
        m["env"] = m["scope"].map(_env_of)
        m["abs_delta"] = (m["mini"] - m["full"]).abs()
        for env, val in m.groupby("env")["abs_delta"].mean().items():
            per_env_runs.setdefault(env, []).append(val)
        kept = mini[["scope", "item_id"]].drop_duplicates().assign(
            env=lambda d: d["scope"].map(_env_of)).groupby("env").size()
        for env, nk in kept.items():
            kept_counts.setdefault(env, []).append(int(nk))

    envs = sorted(per_env_runs, key=lambda e: -np.mean(per_env_runs[e]))
    means = [np.mean(per_env_runs[e]) for e in envs]
    stds = [np.std(per_env_runs[e]) for e in envs]
    tols = [_size_aware_tol(int(np.mean(kept_counts[e])), tolerance) for e in envs]

    fig, ax = plt.subplots(figsize=(la.TWO_COL_WIDTH, la.ONE_COL_HEIGHT + 0.4))
    xpos = np.arange(len(envs))
    ax.bar(xpos, means, yerr=stds, capsize=3, color="#4a7fb5", edgecolor="white",
           error_kw={"elinewidth": 1, "ecolor": "0.3"})
    ax.scatter(xpos, tols, marker="_", s=400, color="#c0392b", zorder=5,
               label="size-aware tol (2σ)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(envs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"mean |Δ {metric}|")
    ax.set_title(f"Per-env score fidelity — mean ± std over {len(minis)} seeds", fontsize=9)
    ax.legend(fontsize=7)
    _save(fig, out_path)


def plot_score_heatmaps(full, mini, out_path: Path, metric: str = "pass_at_k") -> None:
    """Side-by-side heatmaps of mean ``metric`` per (scope × system): full vs mini.

    Both panels share one 0–1 color scale so the eye reads "same picture, lighter
    sampling" rather than a single hard-to-anchor delta. Each cell is annotated
    with its score; mini cells with fewer than ``_SMALL_N`` kept items carry a ``·``
    (their value is small-sample quantized, not a fidelity loss).
    """
    m = _cell_table(full, mini, metric)
    kept = mini[["scope", "item_id"]].drop_duplicates().groupby("scope").size()
    m["n_kept"] = m["scope"].map(kept).fillna(0).astype(int)

    full_p = m.pivot(index="scope", columns="system", values="full").sort_index()
    mini_p = m.pivot(index="scope", columns="system", values="mini").reindex_like(full_p)
    nk = m.pivot(index="scope", columns="system", values="n_kept").reindex_like(full_p)

    n_rows, n_cols = full_p.shape
    # Compact: ~0.34 in per scope row, ~0.62 in per system column, per panel.
    fig_w = 2 * (0.62 * n_cols + 1.0) + 0.8
    fig_h = 0.34 * n_rows + 1.6
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h), sharey=True)

    for ax, pivot, title, annotate_n in [
        (axes[0], full_p, "Full suite", False),
        (axes[1], mini_p, "Corral-mini", True),
    ]:
        data = pivot.values
        im = ax.imshow(data, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9)
        for i in range(n_rows):
            for j in range(n_cols):
                v = data[i, j]
                if np.isnan(v):
                    continue
                n = nk.values[i, j]
                flag = "·" if (annotate_n and not np.isnan(n) and n < _SMALL_N) else ""
                txt_color = "white" if v < 0.55 else "black"
                ax.text(j, i, f"{v:.2f}{flag}", ha="center", va="center",
                        fontsize=6, color=txt_color)

    axes[0].set_yticks(range(n_rows))
    axes[0].set_yticklabels(full_p.index, fontsize=7)
    fig.suptitle(f"Mean {metric} per scope×system pair", fontsize=10, y=1.0)
    note = f"shared 0–1 scale; mini cells with a · have n<{_SMALL_N} kept (small-sample noise)"
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=7,
             style="italic", color="0.4")
    fig.colorbar(im, ax=axes, label=f"mean {metric}", shrink=0.7, pad=0.02)
    _save(fig, out_path)


def plot_tolerance_distribution(selected, out_path: Path, base_tol: float = 0.05) -> None:
    """Distribution of the per-environment size-aware 2-sigma tolerances actually used."""
    kept = (
        selected[["scope", "item_id"]].drop_duplicates()
        .assign(env=lambda d: d["scope"].map(_env_of))
        .groupby("env").size()
    )
    tols = np.array([_size_aware_tol(int(nk), base_tol) for nk in kept.values])
    order = np.argsort(tols)
    envs = kept.index.values[order]
    tvals = tols[order]
    nvals = kept.values[order]

    fig, ax = plt.subplots(figsize=(la.TWO_COL_WIDTH, la.ONE_COL_HEIGHT + 0.4))
    bars = ax.bar(envs, tvals, color="#7a9cc6", edgecolor="white")
    ax.axhline(base_tol, color="0.5", ls=":", label=f"floor {base_tol}")
    for bar, nk in zip(bars, nvals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"n={nk}", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("size-aware tolerance (2σ)")
    ax.set_title("Per-environment fidelity tolerance used", fontsize=9)
    ax.legend(fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _save(fig, out_path)


def plot_full_vs_mini_run(result: dict, out_path: Path, model_label: str = "") -> None:
    """Out-of-sample full-vs-mini comparison for a fresh model run.

    Two panels (Pass@5, Average Score): grouped bars of full vs mini score per
    (environment × agent), with the Kendall-τ and mean \\|Δ\\| annotated. ``result``
    is the dict returned by ``compare_run.compare_full_vs_mini``.
    """
    metrics = [("pass_at_k", "Pass@5"), ("avg_score", "Average Score")]
    fig, axes = plt.subplots(1, 2, figsize=(la.TWO_COL_WIDTH + 1.0, la.ONE_COL_HEIGHT + 0.8))
    for ax, (metric, label) in zip(axes, metrics):
        d = result["metrics"][metric]
        es = d["env_system"].copy()
        es["agent"] = es["system"].str.split("|").str[-1]
        es["row"] = es["env"].astype(str) + "\n" + es["agent"].astype(str)
        es = es.sort_values(["env", "agent"]).reset_index(drop=True)
        x = np.arange(len(es))
        w = 0.38
        ax.bar(x - w/2, es["score_full"], w, label="full", color="#3a3a34",
               edgecolor="white")
        ax.bar(x + w/2, es["score_mini"], w, label="corral-mini", color="#c0763f",
               edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(es["row"], fontsize=6.5)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(f"mean {label}", fontsize=8)
        ax.set_title(f"{label}\nτ={d['kendall_tau']:.2f}, mean|Δ|={d['mean_abs_env_delta']:.3f}, "
                     f"rank {'kept' if d['ranking_preserved'] else 'CHANGED'}", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
    title = "Full vs corral-mini — out-of-sample run"
    if model_label:
        title += f" ({model_label})"
    fig.suptitle(title, fontsize=10, y=1.04)
    _save(fig, out_path)


def plot_strategy_scatter(full, minis_by_strategy: dict, out_path: Path,
                          metric: str = "pass_at_k") -> None:
    """Per scope×system full-vs-mini scatter, **one facet per selection strategy** in a row.

    Faceting (vs overlaying) lets each strategy's scatter be read against the same
    y=x line without the clouds occluding one another. Tighter cloud = more faithful.
    ``minis_by_strategy`` maps strategy name -> mini per-trial DataFrame.
    """
    colors = {"uniform random": "#5b8c5a", "stratified random (B)": "#c0763f",
              "discrimination (A)": "#8a6fb0", "global uniform": "#c0392b"}
    strategies = list(minis_by_strategy)
    n = len(strategies)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.7), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]
    for ax, strat in zip(axes, strategies):
        m = _cell_table(full, minis_by_strategy[strat], metric)
        tau = kendalltau(m["full"], m["mini"]).statistic if len(m) > 1 else 1.0
        ax.scatter(m["full"], m["mini"], s=16, alpha=0.6,
                   color=colors.get(strat, "0.5"),
                   edgecolor="white", linewidth=0.3)
        la.add_identity(ax, color="0.4", ls="--", lw=1)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_title(f"{strat}\ntau={tau:.2f}", fontsize=8)
        ax.set_xlabel(f"Full {metric}", fontsize=8)
    axes[0].set_ylabel(f"Mini {metric}", fontsize=8)
    fig.suptitle("Fidelity per scope×system pair, by selection strategy", fontsize=10, y=1.02)
    _save(fig, out_path)
