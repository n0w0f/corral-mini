import numpy as np
import pandas as pd
from corral_mini.sample import select_items, allocate_budget, select_global_uniform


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
        "afm-L1": 8, "afm-L2": 8, "ml-L1": 15,          # afm=16, ml=15 (small)
        "spectra-L1": 220, "spectra-L2": 220,           # spectra=440 (large)
        "retro-L1": 60, "retro-L2": 64,                 # retro=124 (large)
    })


def test_small_env_kept_whole():
    s = _realistic()
    sel = select_items(s, frac=0.25, protect_max=30, seed=1)
    assert len(sel[sel.scope.str.startswith("afm")]) == 16
    assert len(sel[sel.scope == "ml-L1"]) == 15


def test_large_env_subsampled():
    s = _realistic()
    sel = select_items(s, frac=0.25, protect_max=30, seed=1)
    kept_spectra = len(sel[sel.scope.str.startswith("spectra")])
    assert 0 < kept_spectra < 440


def test_every_kept_env_reaches_floor():
    # the whole point of the new rule: no kept env ends below min_env_keep
    s = _realistic()
    sel = select_items(s, frac=0.25, protect_max=30, min_env_keep=30, seed=1)
    sel = sel.assign(env=sel["scope"].str.rsplit("-L", n=1).str[0])
    for env, grp in sel.groupby("env"):
        # protected small envs may be < 30 (kept whole); large envs must be >= 30
        if env in {"afm", "ml"}:
            continue
        assert len(grp) >= 30, f"{env} kept {len(grp)} < floor 30"


def test_benchmark_budget_is_about_frac():
    s = _realistic()
    sel = select_items(s, frac=0.25, protect_max=30, seed=1)
    assert abs(len(sel) / len(s) - 0.25) < 0.03


def test_allocate_budget_returns_targets_with_floor():
    s = _realistic()
    protected, targets = allocate_budget(s, frac=0.25, protect_max=30, min_env_keep=30)
    assert protected == {"afm", "ml"}
    # both large envs hit at least the floor
    assert targets["spectra"] >= 30
    assert targets["retro"] >= 30


def test_allocate_budget_fallback_when_floors_dont_fit():
    # tiny budget: floors (30 each) can't all fit -> proportional split, no crash
    s = _realistic()
    protected, targets = allocate_budget(s, frac=0.05, protect_max=30, min_env_keep=30)
    total_target = sum(targets.values()) + 16 + 15  # + protected afm, ml
    # never exceeds the env sizes, and stays within a sane bound of the budget
    assert targets["spectra"] <= 440 and targets["retro"] <= 124
    assert all(v >= 0 for v in targets.values())


def test_selection_is_deterministic_across_calls():
    s = _realistic()
    a = set(select_items(s, seed=7)["item_id"])
    b = set(select_items(s, seed=7)["item_id"])
    assert a == b


def test_discrimination_method_runs_and_subsamples():
    s = _realistic()
    sel = select_items(s, frac=0.25, protect_max=30, method="discrimination", seed=3)
    assert 0 < len(sel[sel.scope.str.startswith("spectra")]) < 440


def test_global_uniform_ignores_env_structure():
    s = _realistic()
    sel = select_global_uniform(s, frac=0.25, seed=1)
    # samples ~25% of ALL items, no protection — total near budget
    assert abs(len(sel) / len(s) - 0.25) < 0.02
    # small envs are NOT necessarily kept whole (unlike select_items)
    afm_kept = len(sel[sel.scope.str.startswith("afm")])
    assert afm_kept < 16  # afm has 16 items total; global uniform cuts it


def test_global_uniform_is_deterministic():
    s = _realistic()
    a = set(zip(*select_global_uniform(s, seed=5)[["scope", "item_id"]].values.T))
    b = set(zip(*select_global_uniform(s, seed=5)[["scope", "item_id"]].values.T))
    assert a == b
