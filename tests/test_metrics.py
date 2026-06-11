import pandas as pd
from corral_mini.metrics import pass_at_k_item, avg_score_item, cell_metric

TRIALS = pd.DataFrame(
    {
        "system": ["a"] * 5 + ["b"] * 5,
        "scope": ["spectra-L1"] * 10,
        "item_id": ["t1"] * 10,
        "trial_id": list(range(5)) * 2,
        "success": [False, False, True, False, False,  False] * 1 + [False] * 4,
        "score": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0.0],
    }
)


def test_pass_at_k_item_any_success_is_one():
    out = pass_at_k_item(TRIALS[TRIALS.system == "a"])
    assert out == 1.0


def test_pass_at_k_item_no_success_is_zero():
    out = pass_at_k_item(TRIALS[TRIALS.system == "b"])
    assert out == 0.0


def test_avg_score_item_is_trial_mean():
    out = avg_score_item(TRIALS[TRIALS.system == "a"])
    assert abs(out - 0.2) < 1e-9


def test_cell_metric_means_over_items():
    df = pd.DataFrame(
        {
            "system": ["a", "a", "a", "a"],
            "scope": ["s", "s", "s", "s"],
            "item_id": ["i1", "i1", "i2", "i2"],
            "trial_id": [0, 1, 0, 1],
            "success": [True, False, False, False],
            "score": [1.0, 0.0, 0.0, 0.0],
        }
    )
    out = cell_metric(df, metric="pass_at_k")
    assert out.loc[("s", "a")] == 0.5
