"""Fidelity validation: ranking + per-cell score deltas (spec §7)."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from .metrics import cell_metric


def _system_ranking(trials: pd.DataFrame, metric: str) -> pd.Series:
    """Overall per-system metric (mean over all items), sorted descending."""
    cells = cell_metric(trials, metric)  # index (scope, system)
    overall = cells.groupby("system").mean().sort_values(ascending=False)
    return overall


def _count_inversions(full_order: list[str], mini_rank: dict[str, int]) -> int:
    """Count pairs whose relative order flips between full and mini."""
    inv = 0
    for i in range(len(full_order)):
        for j in range(i + 1, len(full_order)):
            a, b = full_order[i], full_order[j]
            if mini_rank[a] > mini_rank[b]:
                inv += 1
    return inv


def _metric_report(full: pd.DataFrame, mini: pd.DataFrame, metric: str, tolerance: float) -> dict:
    full_rank = _system_ranking(full, metric)
    mini_rank = _system_ranking(mini, metric)
    systems = list(full_rank.index)
    mini_aligned = mini_rank.reindex(systems)

    tau = kendalltau(full_rank.values, mini_aligned.values).statistic
    rho = spearmanr(full_rank.values, mini_aligned.values).statistic
    mini_pos = {s: i for i, s in enumerate(mini_rank.sort_values(ascending=False).index)}
    inversions = _count_inversions(systems, mini_pos)

    full_cells = cell_metric(full, metric)
    mini_cells = cell_metric(mini, metric)
    common = full_cells.index.intersection(mini_cells.index)
    deltas = (mini_cells.reindex(common) - full_cells.reindex(common)).abs()

    return {
        "kendall_tau_overall": float(tau) if not np.isnan(tau) else 1.0,
        "spearman_overall": float(rho) if not np.isnan(rho) else 1.0,
        "inversions_overall": int(inversions),
        "max_abs_cell_delta": float(deltas.max()) if len(deltas) else 0.0,
        "mean_abs_cell_delta": float(deltas.mean()) if len(deltas) else 0.0,
        "cells_over_tolerance": int((deltas > tolerance).sum()),
    }


def validate_fidelity(full: pd.DataFrame, mini: pd.DataFrame, tolerance: float = 0.05) -> dict:
    """Compare mini subset to full. Pass@5 is the hard gate; avg_score secondary."""
    pak = _metric_report(full, mini, "pass_at_k", tolerance)
    avg = _metric_report(full, mini, "avg_score", tolerance)
    passed = (
        pak["inversions_overall"] == 0
        and pak["max_abs_cell_delta"] <= tolerance
        and avg["inversions_overall"] == 0
    )
    return {"pass_at_k": pak, "avg_score": avg, "tolerance": tolerance, "passed": bool(passed)}
