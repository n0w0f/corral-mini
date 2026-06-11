"""Per-item statistics that drive selection (spec §5)."""
import numpy as np
import pandas as pd
from .metrics import _item_metric_frame

_DEGENERATE_LO = 0.05
_DEGENERATE_HI = 0.95


def compute_item_stats(trials: pd.DataFrame) -> pd.DataFrame:
    """Compute difficulty, discrimination, trial_variance, degenerate per item.

    - difficulty: mean per-trial success across all systems × trials.
    - discrimination: Pearson corr between an item's per-system pass@5 and each
      system's overall pass@5 (leaderboard metric space).
    - trial_variance: mean over systems of per-system trial-success variance.
    - degenerate: difficulty outside (0.05, 0.95) — near-constant, low info.
    """
    # difficulty: fine-grained per-trial mean
    difficulty = (
        trials.groupby(["scope", "item_id"])["success"]
        .mean().rename("difficulty").reset_index()
    )

    # trial variance: per system variance of success, averaged over systems
    per_sys_var = (
        trials.groupby(["scope", "item_id", "system"])["success"]
        .var(ddof=0).rename("v").reset_index()
    )
    trial_var = (
        per_sys_var.groupby(["scope", "item_id"])["v"].mean()
        .rename("trial_variance").reset_index()
    )

    # discrimination: item pass@5 per system vs system overall pass@5
    item_pak = _item_metric_frame(trials, "pass_at_k")  # scope,system,item_id,value
    system_overall = item_pak.groupby("system")["value"].mean()  # system -> overall pass@5

    disc_rows = []
    for (scope, item_id), grp in item_pak.groupby(["scope", "item_id"]):
        merged = grp.set_index("system")["value"]
        overall = system_overall.reindex(merged.index)
        if merged.nunique() <= 1 or overall.nunique() <= 1:
            r = np.nan
        else:
            r = float(np.corrcoef(merged.values, overall.values)[0, 1])
        disc_rows.append({"scope": scope, "item_id": item_id, "discrimination": r})
    discrimination = pd.DataFrame(disc_rows)

    stats = (
        difficulty.merge(discrimination, on=["scope", "item_id"])
        .merge(trial_var, on=["scope", "item_id"])
    )
    stats["degenerate"] = (
        (stats["difficulty"] < _DEGENERATE_LO) | (stats["difficulty"] > _DEGENERATE_HI)
    )
    return stats
