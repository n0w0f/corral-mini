"""Metric primitives. All metrics derive from the per-trial table (source of truth)."""
import pandas as pd


def pass_at_k_item(item_trials: pd.DataFrame) -> float:
    """Pass@k for one item×system: 1.0 if any trial succeeded, else 0.0."""
    return float(item_trials["success"].any())


def avg_score_item(item_trials: pd.DataFrame) -> float:
    """Average trial score for one item×system."""
    return float(item_trials["score"].mean())


def _item_metric_frame(trials: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Collapse per-trial rows to one metric value per (scope, system, item_id)."""
    if metric == "pass_at_k":
        agg = trials.groupby(["scope", "system", "item_id"])["success"].any().astype(float)
    elif metric == "avg_score":
        agg = trials.groupby(["scope", "system", "item_id"])["score"].mean()
    else:
        raise ValueError(f"Unknown metric: {metric}")
    return agg.rename("value").reset_index()


def cell_metric(trials: pd.DataFrame, metric: str = "pass_at_k") -> pd.Series:
    """Per-cell metric: mean of item-level metric over items in each (scope, system)."""
    items = _item_metric_frame(trials, metric)
    return items.groupby(["scope", "system"])["value"].mean()
