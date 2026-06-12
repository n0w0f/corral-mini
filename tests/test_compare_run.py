import json
from pathlib import Path

import pandas as pd

from corral_mini.compare_run import compare_full_vs_mini, render_comparison_md


def _trials(system, scope, item, val):
    return pd.DataFrame({
        "system": [system] * 5, "scope": [scope] * 5, "item_id": [item] * 5,
        "trial_id": list(range(5)), "success": [val] * 5, "score": [float(val)] * 5,
    })


def _full():
    # react beats tool_calling everywhere; 4 items per scope
    frames = []
    for sys, base in [("m|react", 1), ("m|tool_calling", 0)]:
        for scope in ["retro-L1", "spectra-L1"]:
            for n in range(4):
                val = base if n < 3 else (1 - base)  # slight variation
                frames.append(_trials(sys, scope, f"{scope}#{n}", val))
    return pd.concat(frames, ignore_index=True)


def test_compare_preserves_ranking(tmp_path):
    full = _full()
    manifest = {"scopes": {
        "retro-L1": {"item_ids": ["retro-L1#0", "retro-L1#1"]},
        "spectra-L1": {"item_ids": ["spectra-L1#0", "spectra-L1#1"]},
    }}
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(manifest))

    res = compare_full_vs_mini(full, mp)
    pak = res["metrics"]["pass_at_k"]
    assert pak["ranking_preserved"] is True
    assert pak["order_full"][0] == "m|react"
    # coverage recorded for both scopes
    assert res["coverage"]["retro-L1"]["full"] == 4
    assert res["coverage"]["retro-L1"]["mini"] == 2

    md = render_comparison_md(res, "m")
    assert "Pass@5" in md and "react" in md
