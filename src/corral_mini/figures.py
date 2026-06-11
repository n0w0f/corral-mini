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

# tercile colors matching the difficulty-band scheme (hard / medium / easy)
_BAND_COLORS = ["#9bb8d3", "#a9c4a0", "#e0a99b"]
_BAND_LABELS = ["hard", "medium", "easy"]
_SMALL_N = 5  # cells with fewer kept items than this are flagged as noisy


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


def plot_cell_scatter(full, mini, out_path: Path, metric: str = "pass_at_k") -> None:
    """Scatter of mini vs full score per scope×system pair, **colored by full
    Pass@5 level** and **sized by kept-sample size**.

    One point = one scope evaluated on one model-agent system. Coloring by the
    score level shows whether high-scoring (saturated) pairs drift differently
    from low-scoring ones; sizing by n makes small-sample scatter visually obvious.
    """
    m = _cell_table(full, mini, metric)
    # kept items per scope, to size the dots
    kept = mini[["scope", "item_id"]].drop_duplicates().groupby("scope").size()
    m["n_kept"] = m["scope"].map(kept).fillna(1)

    x, y = m["full"].values, m["mini"].values
    tau_pair = kendalltau(x, y).statistic if len(x) > 1 else 1.0

    fig, ax = plt.subplots(figsize=(la.ONE_COL_WIDTH + 1.2, la.ONE_COL_WIDTH + 1.2))
    sizes = 12 + (m["n_kept"].values / m["n_kept"].max()) * 90
    sc = ax.scatter(x, y, c=m["full"].values, cmap="viridis", s=sizes,
                    alpha=0.8, edgecolor="white", linewidth=0.3, vmin=0, vmax=1)
    la.add_identity(ax, color="0.4", ls="--", lw=1)
    ax.set_xlabel(f"Full {metric}")
    ax.set_ylabel(f"Mini {metric}")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Fidelity per scope×system pair\ntau={tau_pair:.3f}  "
                 f"(1 point = 1 scope×system; dot size = kept n)", fontsize=9)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label(f"full {metric} level", fontsize=8)
    _save(fig, out_path)


def plot_score_delta_bars(full, mini, out_path: Path, metric: str = "pass_at_k",
                          tolerance: float = 0.05) -> None:
    """Per-environment mean |delta| bars against each env's **own** size-aware
    tolerance (not a flat line). Protected (kept-whole) envs are hatched and
    labelled, since their zero delta is by construction, not a fidelity result.
    """
    m = _cell_table(full, mini, metric)
    m["env"] = m["scope"].map(_env_of)
    m["abs_delta"] = (m["mini"] - m["full"]).abs()

    kept = mini[["scope", "item_id"]].drop_duplicates().assign(
        env=lambda d: d["scope"].map(_env_of)).groupby("env").size()
    full_n = full[["scope", "item_id"]].drop_duplicates().assign(
        env=lambda d: d["scope"].map(_env_of)).groupby("env").size()

    by_env = m.groupby("env")["abs_delta"].mean().sort_values(ascending=False)
    envs = by_env.index.tolist()
    tols = [_size_aware_tol(int(kept.get(e, 1)), tolerance) for e in envs]
    protected = [bool(kept.get(e, 0) == full_n.get(e, -1)) for e in envs]

    fig, ax = plt.subplots(figsize=(la.TWO_COL_WIDTH, la.ONE_COL_HEIGHT + 0.4))
    xpos = np.arange(len(envs))
    for i, (e, val, prot) in enumerate(zip(envs, by_env.values, protected)):
        ax.bar(i, val, color="0.6" if prot else "#5b8c5a",
               hatch="//" if prot else None, edgecolor="white")
    # each env's own tolerance as stepped markers
    ax.scatter(xpos, tols, marker="_", s=400, color="#c0392b", zorder=5,
               label="size-aware tol (2σ)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(
        [f"{e}\n(whole)" if p else e for e, p in zip(envs, protected)],
        rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"mean |Δ {metric}|")
    ax.set_title("Per-environment score fidelity vs its own tolerance", fontsize=9)
    ax.legend(fontsize=7)
    _save(fig, out_path)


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


def plot_score_change_heatmap(full, mini, out_path: Path, metric: str = "pass_at_k",
                              relative: bool = False) -> None:
    """Heatmap of score change per (scope × system), **annotated with kept-n**.

    Cells with fewer than ``_SMALL_N`` kept items are marked with a dot — their
    swings are small-sample quantization, not fidelity loss.
    """
    m = _cell_table(full, mini, metric)
    kept = mini[["scope", "item_id"]].drop_duplicates().groupby("scope").size()
    m["n_kept"] = m["scope"].map(kept).fillna(0).astype(int)

    if relative:
        m["delta"] = np.where(m["full"] > 0, (m["mini"] - m["full"]) / m["full"] * 100, np.nan)
        label, vmax = "% change in mean Pass@5", 50.0
        note = "relative % explodes when the full base score is tiny — prefer the absolute version"
    else:
        m["delta"] = (m["mini"] - m["full"]) * 100  # percentage points
        label, vmax = "Δ mean Pass@5 (points)", 25.0
        note = f"protected envs = 0 (kept whole); scopes with a · have n<{_SMALL_N} kept (small-sample noise)"

    pivot = m.pivot(index="scope", columns="system", values="delta").sort_index()
    nk = m.pivot(index="scope", columns="system", values="n_kept").reindex_like(pivot)
    data = pivot.values

    fig, ax = plt.subplots(figsize=(1.5 * pivot.shape[1] + 3, 0.5 * pivot.shape[0] + 2))
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                continue
            n = nk.values[i, j]
            flag = "·" if (not np.isnan(n) and n < _SMALL_N) else ""
            ax.text(j, i, f"{v:.0f}{flag}", ha="center", va="center",
                    fontsize=7, color="black")
    ax.set_title(f"Score change: mini − full ({'relative' if relative else 'absolute'})",
                 fontsize=9)
    ax.text(0.5, -0.22, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=7, style="italic", color="0.4")
    fig.colorbar(im, ax=ax, label=label, shrink=0.8)
    _save(fig, out_path)


def plot_difficulty_distribution(stats, selected, out_path: Path,
                                 scope: str | None = None) -> None:
    """Difficulty histogram with tercile bands and full-mean vs kept-mean markers."""
    s = stats if scope is None else stats[stats["scope"] == scope]
    sel = selected if scope is None else selected[selected["scope"] == scope]
    diffs = s["difficulty"].values

    order = s["difficulty"].rank(method="first")
    n = len(s)
    band = np.floor((order - 1) / n * 3).astype(int).clip(0, 2)
    edges = [s["difficulty"][band == b].max() for b in range(2)]

    fig, ax = plt.subplots(figsize=(la.ONE_COL_WIDTH + 1.5, la.ONE_COL_HEIGHT + 0.5))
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
    ax.text(full_mean, ymax * 0.95, "full mean", fontsize=7, ha="left")
    ax.text(kept_mean, ymax * 0.86, "kept mean", fontsize=7, ha="left", color="#d9694f")

    ax.set_xlabel("difficulty $d_i$")
    ax.set_ylabel("count")
    ax.set_title(f"Difficulty distribution{'' if scope is None else f' — {scope}'}\n"
                 f"full {full_mean:.3f} vs kept {kept_mean:.3f}", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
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


def plot_strategy_comparison(comparison: dict, out_path: Path) -> None:
    """Grouped bars comparing selection strategies on fidelity metrics.

    ``comparison`` maps strategy -> {"mean_env_delta", "max_env_delta",
    "kendall_tau", ...}.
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

    fig, ax = plt.subplots(figsize=(la.TWO_COL_WIDTH, la.ONE_COL_HEIGHT + 0.4))
    for i, strat in enumerate(strategies):
        vals = [comparison[strat][k] for k, _ in metrics]
        ax.bar(x + i * width, vals, width, label=strat, color=colors[i % len(colors)],
               edgecolor="white")
    ax.set_xticks(x + width * (len(strategies) - 1) / 2)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("value")
    ax.set_title("Selection-strategy comparison (lower Δ better; τ→1 better)", fontsize=9)
    ax.legend(fontsize=7)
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
