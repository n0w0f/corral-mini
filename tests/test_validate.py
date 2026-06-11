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

FULL = pd.concat([
    _trials("A", f"i{n}", "s", [1, 1, 1, 1, 1]) for n in range(8)
] + [
    _trials("B", f"i{n}", "s", [0, 0, 0, 0, 0]) for n in range(8)
], ignore_index=True)


def test_validate_reports_ranking_preserved():
    subset_ids = ["i0", "i1"]
    mini = FULL[FULL.item_id.isin(subset_ids)]
    report = validate_fidelity(FULL, mini)
    assert report["pass_at_k"]["kendall_tau_overall"] == 1.0
    assert report["pass_at_k"]["inversions_overall"] == 0


def test_validate_reports_cell_deltas():
    subset_ids = ["i0", "i1"]
    mini = FULL[FULL.item_id.isin(subset_ids)]
    report = validate_fidelity(FULL, mini)
    assert report["pass_at_k"]["max_abs_cell_delta"] == 0.0


def test_validate_passes_gate_when_within_tolerance():
    subset_ids = ["i0", "i1"]
    mini = FULL[FULL.item_id.isin(subset_ids)]
    report = validate_fidelity(FULL, mini, tolerance=0.05)
    assert report["passed"] is True
