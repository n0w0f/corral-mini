import numpy as np
import pandas as pd
from corral_mini.figures import (
    plot_cell_scatter,
    plot_score_delta_bars,
    plot_score_delta_bars_seeded,
    plot_score_change_heatmap,
    plot_difficulty_distribution,
    plot_tolerance_distribution,
    plot_strategy_comparison,
    plot_strategy_scatter,
)


def _trials(system, item, scope, val):
    return pd.DataFrame({
        "system": [system] * 5, "scope": [scope] * 5, "item_id": [item] * 5,
        "trial_id": list(range(5)),
        "success": [val] * 5, "score": [float(val)] * 5,
    })


FULL = pd.concat(
    [_trials(s, f"{scope}#{n}", scope, n % 2)
     for s in ["A", "B"] for scope in ["spectra-L1", "wetlab-L1"] for n in range(6)],
    ignore_index=True,
)
MINI = FULL[FULL.item_id.str.endswith(("#0", "#1"))]


def _stats(scope, n):
    diffs = np.linspace(0.1, 0.9, n)
    return pd.DataFrame({
        "scope": [scope] * n, "item_id": [f"{scope}#{i}" for i in range(n)],
        "difficulty": diffs, "discrimination": np.linspace(0, 1, n),
        "trial_variance": [0.0] * n, "degenerate": diffs > 0.95,
    })


STATS = pd.concat([_stats("spectra-L1", 12), _stats("wetlab-L1", 12)], ignore_index=True)
SELECTED = pd.concat([_stats("spectra-L1", 12).iloc[::3],
                      _stats("wetlab-L1", 12).iloc[::3]], ignore_index=True)


def test_plot_cell_scatter_writes_png(tmp_path):
    out = tmp_path / "scatter.png"
    plot_cell_scatter(FULL, MINI, out, metric="pass_at_k")
    assert out.exists() and out.stat().st_size > 0


def test_plot_score_delta_bars_writes_png(tmp_path):
    out = tmp_path / "bars.png"
    plot_score_delta_bars(FULL, MINI, out, metric="pass_at_k", tolerance=0.05)
    assert out.exists() and out.stat().st_size > 0


def test_plot_score_change_heatmap_abs_and_pct(tmp_path):
    a = tmp_path / "hm_abs.png"
    p = tmp_path / "hm_pct.png"
    plot_score_change_heatmap(FULL, MINI, a, relative=False)
    plot_score_change_heatmap(FULL, MINI, p, relative=True)
    assert a.stat().st_size > 0 and p.stat().st_size > 0


def test_plot_difficulty_distribution_writes_png(tmp_path):
    out = tmp_path / "diff.png"
    plot_difficulty_distribution(STATS, SELECTED, out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_tolerance_distribution_writes_png(tmp_path):
    out = tmp_path / "tol.png"
    plot_tolerance_distribution(SELECTED, out, base_tol=0.05)
    assert out.exists() and out.stat().st_size > 0


def test_plot_strategy_comparison_writes_png(tmp_path):
    out = tmp_path / "cmp.png"
    comparison = {
        "uniform random": {"mean_env_delta": 0.05, "max_env_delta": 0.1,
                           "inversions": 1, "kendall_tau": 0.9},
        "stratified random (B)": {"mean_env_delta": 0.02, "max_env_delta": 0.08,
                                  "inversions": 0, "kendall_tau": 1.0},
    }
    plot_strategy_comparison(comparison, out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_score_delta_bars_seeded_writes_png(tmp_path):
    out = tmp_path / "seeded.png"
    minis = [MINI, FULL[FULL.item_id.str.endswith(("#2", "#3"))]]
    plot_score_delta_bars_seeded(FULL, minis, out, "pass_at_k", 0.05)
    assert out.exists() and out.stat().st_size > 0


def test_plot_strategy_scatter_writes_png(tmp_path):
    out = tmp_path / "strat_scatter.png"
    minis_by_strategy = {
        "uniform random": MINI,
        "stratified random (B)": FULL[FULL.item_id.str.endswith(("#0", "#2"))],
    }
    plot_strategy_scatter(FULL, minis_by_strategy, out, "pass_at_k")
    assert out.exists() and out.stat().st_size > 0
