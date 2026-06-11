"""Fidelity validation (spec §7).

Hard gates:
  - Ranking preserved at overall AND per-environment level (0 inversions; ties
    below ``tie_eps`` are exempt).
  - Per-environment score within a size-aware tolerance
    ``max(base_tol, sqrt(0.25 / n_kept_env))``.

Per scope×system cell deltas are reported as diagnostics only — binary-Pass@5
binomial noise dominates them at 25% sampling, so they are not gated.
"""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from .metrics import _item_metric_frame, cell_metric


def _env_of(scope: str) -> str:
    return scope.rsplit("-L", 1)[0]


def _env_system_scores(trials: pd.DataFrame, metric: str) -> pd.Series:
    """Item-weighted metric per (env, system)."""
    items = _item_metric_frame(trials, metric)
    items = items.assign(env=items["scope"].map(_env_of))
    return items.groupby(["env", "system"])["value"].mean()


def _overall_scores(trials: pd.DataFrame, metric: str) -> pd.Series:
    """Env-balanced overall metric per system (mean over environments)."""
    return _env_system_scores(trials, metric).groupby("system").mean()


def _count_inversions(full_ranked: pd.Series, mini: pd.Series, tie_eps: float) -> int:
    """Inversions between full and mini system orderings; ties in full exempt."""
    systems = list(full_ranked.index)
    inv = 0
    for i in range(len(systems)):
        for j in range(i + 1, len(systems)):
            a, b = systems[i], systems[j]
            if abs(full_ranked[a] - full_ranked[b]) < tie_eps:
                continue  # genuine tie in full — order is arbitrary
            if mini.get(a, 0.0) < mini.get(b, 0.0):
                inv += 1
    return inv


def _ranking_report(full: pd.DataFrame, mini: pd.DataFrame, metric: str, tie_eps: float) -> dict:
    full_ov = _overall_scores(full, metric).sort_values(ascending=False)
    mini_ov = _overall_scores(mini, metric).reindex(full_ov.index)
    tau = kendalltau(full_ov.values, mini_ov.values).statistic
    rho = spearmanr(full_ov.values, mini_ov.values).statistic
    inversions = _count_inversions(full_ov, mini_ov, tie_eps)
    return {
        "kendall_tau_overall": float(tau) if not np.isnan(tau) else 1.0,
        "spearman_overall": float(rho) if not np.isnan(rho) else 1.0,
        "inversions_overall": int(inversions),
    }


def _per_env_score_report(
    full: pd.DataFrame, mini: pd.DataFrame, metric: str, base_tol: float
) -> dict:
    full_es = _env_system_scores(full, metric)
    mini_es = _env_system_scores(mini, metric)
    common = full_es.index.intersection(mini_es.index)
    deltas = (mini_es.reindex(common) - full_es.reindex(common)).abs()

    # kept (scope, item) cells per env -> size-aware tolerance. Count CELLS, not
    # unique item_ids: scores are item-weighted over (scope, item) cells, and an
    # item_id can recur across scopes within an env, so nunique() would undercount.
    kept_items = (
        mini[["scope", "item_id"]].drop_duplicates().assign(
            env=lambda d: d["scope"].map(_env_of)
        ).groupby("env").size()
    )
    df = deltas.reset_index()
    df.columns = ["env", "system", "delta"]
    df["n_kept"] = df["env"].map(kept_items).fillna(1)
    # 2-sigma band: 1*SE would be exceeded ~32% of the time by noise alone.
    df["tol"] = np.maximum(base_tol, 2.0 * np.sqrt(0.25 / df["n_kept"]))
    df["over"] = df["delta"] > df["tol"]

    return {
        "max_abs_env_delta": float(df["delta"].max()) if len(df) else 0.0,
        "mean_abs_env_delta": float(df["delta"].mean()) if len(df) else 0.0,
        "env_cells_over_tolerance": int(df["over"].sum()),
        "n_env_cells": int(len(df)),
    }


def _per_cell_diagnostic(full: pd.DataFrame, mini: pd.DataFrame, metric: str, base_tol: float) -> dict:
    full_cells = cell_metric(full, metric)
    mini_cells = cell_metric(mini, metric)
    common = full_cells.index.intersection(mini_cells.index)
    deltas = (mini_cells.reindex(common) - full_cells.reindex(common)).abs()
    return {
        "max_abs_cell_delta": float(deltas.max()) if len(deltas) else 0.0,
        "mean_abs_cell_delta": float(deltas.mean()) if len(deltas) else 0.0,
        "cells_over_base_tol": int((deltas > base_tol).sum()),
        "n_cells": int(len(deltas)),
    }


def _metric_report(full, mini, metric, base_tol, tie_eps) -> dict:
    return {
        **_ranking_report(full, mini, metric, tie_eps),
        **_per_env_score_report(full, mini, metric, base_tol),
        "per_cell_diagnostic": _per_cell_diagnostic(full, mini, metric, base_tol),
    }


def validate_fidelity(
    full: pd.DataFrame,
    mini: pd.DataFrame,
    tolerance: float = 0.05,
    tie_eps: float = 0.02,
) -> dict:
    """Compare mini subset to full.

    Hard gate (Pass@5): ranking preserved (0 inversions, where systems whose
    full-benchmark scores differ by < ``tie_eps`` are treated as tied and exempt)
    AND every env×system within the size-aware 2-sigma tolerance
    ``max(tolerance, 2*sqrt(0.25/n_kept_env))``. Secondary (avg_score): ranking
    preserved. The reported Kendall tau is tau-b (handles exact ties); ``tie_eps``
    additionally exempts near-ties from the inversion count.
    """
    pak = _metric_report(full, mini, "pass_at_k", tolerance, tie_eps)
    avg = _metric_report(full, mini, "avg_score", tolerance, tie_eps)
    passed = (
        pak["inversions_overall"] == 0
        and pak["env_cells_over_tolerance"] == 0
        and avg["inversions_overall"] == 0
    )
    return {
        "pass_at_k": pak,
        "avg_score": avg,
        "tolerance": tolerance,
        "tie_eps": tie_eps,
        "passed": bool(passed),
    }
