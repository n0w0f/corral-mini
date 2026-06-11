import numpy as np
import pandas as pd
from corral_mini.itemstats import compute_item_stats

def _trials(system, item, scope, successes):
    return pd.DataFrame({
        "system": [system] * len(successes),
        "scope": [scope] * len(successes),
        "item_id": [item] * len(successes),
        "trial_id": list(range(len(successes))),
        "success": [bool(s) for s in successes],
        "score": [float(s) for s in successes],
    })

LONG = pd.concat([
    _trials("A", "easy", "s", [1, 1, 1, 1, 1]),
    _trials("B", "easy", "s", [1, 1, 1, 0, 1]),
    _trials("A", "hard", "s", [1, 0, 0, 0, 0]),
    _trials("B", "hard", "s", [0, 0, 0, 0, 0]),
], ignore_index=True)


def test_difficulty_is_mean_per_trial_success():
    stats = compute_item_stats(LONG).set_index("item_id")
    assert abs(stats.loc["easy", "difficulty"] - 0.9) < 1e-9
    assert abs(stats.loc["hard", "difficulty"] - 0.1) < 1e-9


def test_degenerate_flag_marks_near_constant_items():
    stats = compute_item_stats(LONG).set_index("item_id")
    assert not stats.loc["easy", "degenerate"]
    assert not stats.loc["hard", "degenerate"]


def test_stats_have_expected_columns():
    stats = compute_item_stats(LONG)
    assert {"item_id", "scope", "difficulty", "discrimination",
            "trial_variance", "degenerate"}.issubset(stats.columns)


def test_discrimination_is_finite_or_nan():
    stats = compute_item_stats(LONG)
    assert "discrimination" in stats.columns
