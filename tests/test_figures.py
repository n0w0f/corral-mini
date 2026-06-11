import pandas as pd
from corral_mini.figures import plot_cell_scatter, plot_score_delta_bars

def _trials(system, item, scope, val):
    return pd.DataFrame({
        "system": [system] * 5, "scope": [scope] * 5, "item_id": [item] * 5,
        "trial_id": list(range(5)),
        "success": [val] * 5, "score": [float(val)] * 5,
    })

FULL = pd.concat([_trials(s, f"i{n}", "spectra-L1", n % 2)
                  for s in ["A", "B"] for n in range(6)], ignore_index=True)
MINI = FULL[FULL.item_id.isin(["i0", "i1"])]


def test_plot_cell_scatter_writes_png(tmp_path):
    out = tmp_path / "scatter.png"
    plot_cell_scatter(FULL, MINI, out, metric="pass_at_k")
    assert out.exists() and out.stat().st_size > 0


def test_plot_score_delta_bars_writes_png(tmp_path):
    out = tmp_path / "bars.png"
    plot_score_delta_bars(FULL, MINI, out, metric="pass_at_k", tolerance=0.05)
    assert out.exists() and out.stat().st_size > 0
