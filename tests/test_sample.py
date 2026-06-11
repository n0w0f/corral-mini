import numpy as np
import pandas as pd
from corral_mini.sample import select_items, allocate_budget


def _stats_multi(spec):
    """Build a stats frame from {scope: n_items}. Difficulty spread over (0.1,0.9)."""
    rows = []
    for scope, n in spec.items():
        diffs = np.linspace(0.1, 0.9, n)
        for i in range(n):
            d = float(diffs[i])
            rows.append({
                "scope": scope,
                "item_id": f"{scope}#{i}",
                "difficulty": d,
                "discrimination": float(i) / n,
                "trial_variance": 0.0,
                "degenerate": d < 0.05 or d > 0.95,
            })
    return pd.DataFrame(rows)


def _realistic():
    # small envs (<=30) kept whole; large envs subsampled
    return _stats_multi({
        "afm-L1": 8, "afm-L2": 8, "ml-L1": 15,          # small envs
        "spectra-L1": 220, "wetlab-L1": 60,             # large envs
    })


def test_small_env_kept_whole():
    s = _realistic()
    sel = select_items(s, frac=0.25, protect_max=30, seed=1)
    # afm total = 16 (<=30) and ml = 15 -> both kept whole
    assert len(sel[sel.scope.str.startswith("afm")]) == 16
    assert len(sel[sel.scope == "ml-L1"]) == 15


def test_large_env_subsampled():
    s = _realistic()
    sel = select_items(s, frac=0.25, protect_max=30, seed=1)
    kept_spectra = len(sel[sel.scope == "spectra-L1"])
    assert kept_spectra < 220  # subsampled
    assert kept_spectra > 0


def test_benchmark_budget_is_about_frac():
    s = _realistic()
    sel = select_items(s, frac=0.25, protect_max=30, seed=1)
    total = len(s)
    assert abs(len(sel) / total - 0.25) < 0.03  # lands near 25% overall


def test_allocate_budget_protects_small_envs():
    s = _realistic()
    protected, frac_large = allocate_budget(s, frac=0.25, protect_max=30)
    assert protected == {"afm", "ml"}
    assert 0.0 < frac_large < 1.0


def test_selection_is_deterministic_across_calls():
    s = _realistic()
    a = set(select_items(s, seed=7)["item_id"])
    b = set(select_items(s, seed=7)["item_id"])
    assert a == b


def test_random_method_preserves_mean_difficulty():
    s = _stats_multi({"spectra-L1": 220})  # single large env
    sel = select_items(s, frac=0.25, protect_max=30, method="random", seed=3)
    assert abs(sel["difficulty"].mean() - s["difficulty"].mean()) < 0.1


def test_discrimination_method_runs_and_subsamples():
    s = _stats_multi({"spectra-L1": 220})
    sel = select_items(s, frac=0.25, protect_max=30, method="discrimination", seed=3)
    assert 0 < len(sel) < 220
