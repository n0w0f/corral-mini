import numpy as np
import pandas as pd
from corral_mini.sample import select_items

def _stats(scope, ids, diffs, discs):
    return pd.DataFrame({
        "scope": [scope] * len(ids),
        "item_id": ids,
        "difficulty": diffs,
        "discrimination": discs,
        "trial_variance": [0.0] * len(ids),
        "degenerate": [d < 0.05 or d > 0.95 for d in diffs],
    })


def test_small_scope_kept_whole():
    s = _stats("afm-L1", ["a", "b", "c"], [0.2, 0.5, 0.8], [0.5, 0.5, 0.5])
    sel = select_items(s, frac=0.25, min_floor=1, small_scope_max=4, seed=1)
    assert set(sel[sel.scope == "afm-L1"]["item_id"]) == {"a", "b", "c"}


def test_large_scope_keeps_roughly_frac():
    ids = [f"i{n}" for n in range(20)]
    diffs = list(np.linspace(0.1, 0.9, 20))
    discs = list(np.linspace(0.0, 1.0, 20))
    s = _stats("spectra-L1", ids, diffs, discs)
    sel = select_items(s, frac=0.25, min_floor=1, small_scope_max=4, seed=1)
    n = len(sel[sel.scope == "spectra-L1"])
    assert n == 5


def test_selection_is_deterministic():
    ids = [f"i{n}" for n in range(20)]
    diffs = list(np.linspace(0.1, 0.9, 20))
    discs = list(np.linspace(0.0, 1.0, 20))
    s = _stats("spectra-L1", ids, diffs, discs)
    a = set(select_items(s, seed=7)["item_id"])
    b = set(select_items(s, seed=7)["item_id"])
    assert a == b


def test_selection_preserves_mean_difficulty_closely():
    ids = [f"i{n}" for n in range(20)]
    diffs = list(np.linspace(0.1, 0.9, 20))
    discs = [0.5] * 20
    s = _stats("spectra-L1", ids, diffs, discs)
    sel = select_items(s, frac=0.25, seed=3)
    full_mean = np.mean(diffs)
    sel_mean = sel["difficulty"].mean()
    assert abs(sel_mean - full_mean) < 0.15
