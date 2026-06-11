import pandas as pd
from corral_mini.validate import validate_fidelity


def _trials(system, item, scope, successes):
    return pd.DataFrame({
        "system": [system] * len(successes),
        "scope": [scope] * len(successes),
        "item_id": [item] * len(successes),
        "trial_id": list(range(len(successes))),
        "success": [bool(s) for s in successes],
        "score": [float(s) for s in successes],
    })


def _build(env_scopes, system_skill):
    """system_skill: {system: prob}. Item i passes if (i % 5) / 5 < skill."""
    frames = []
    for system, skill in system_skill.items():
        for scope, n in env_scopes.items():
            for i in range(n):
                passed = 1 if ((i % 5) / 5.0) < skill else 0
                frames.append(_trials(system, f"{scope}#{i}", scope, [passed] * 5))
    return pd.concat(frames, ignore_index=True)


# A strictly dominates B; two envs each with enough items.
FULL = _build(
    {"spectra-L1": 40, "wetlab-L1": 40},
    {"A": 0.9, "B": 0.3},
)


def test_ranking_preserved_overall():
    mini = FULL[FULL.item_id.str.endswith(("#0", "#5", "#10", "#15", "#20"))]
    report = validate_fidelity(FULL, mini)
    assert report["pass_at_k"]["kendall_tau_overall"] == 1.0
    assert report["pass_at_k"]["inversions_overall"] == 0


def test_report_has_env_level_keys():
    mini = FULL[FULL.item_id.str.endswith(("#0", "#5", "#10", "#15", "#20"))]
    report = validate_fidelity(FULL, mini)
    pak = report["pass_at_k"]
    assert "max_abs_env_delta" in pak
    assert "env_cells_over_tolerance" in pak
    assert "per_cell_diagnostic" in pak


def test_full_vs_full_passes_cleanly():
    report = validate_fidelity(FULL, FULL)
    assert report["passed"] is True
    assert report["pass_at_k"]["max_abs_env_delta"] == 0.0


def test_size_aware_tolerance_keeps_ranking_clean_with_small_env():
    full = _build({"spectra-L1": 40, "afm-L1": 3}, {"A": 0.9, "B": 0.3})
    mini = full[
        (full.scope.eq("afm-L1") & full.item_id.str.endswith("#0"))
        | full.scope.eq("spectra-L1")
    ]
    report = validate_fidelity(full, mini, tolerance=0.05)
    assert report["pass_at_k"]["inversions_overall"] == 0
