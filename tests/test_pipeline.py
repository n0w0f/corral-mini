import json
from pathlib import Path
import pandas as pd
from pipeline import run_pipeline


def _make_reports(path: Path):
    """Two systems; one large env (subsampled) + one small env (protected)."""
    rows = []
    for model, agent in [("claude-4.5", "react"), ("gpt-4o", "react")]:
        for env, level, n_items in [("spectra", 1, 80), ("afm", 1, 3)]:
            task_results = {}
            for i in range(n_items):
                succ = (i % 2 == 0) if model == "claude-4.5" else (i % 4 == 0)
                trials = [{"trial_id": t, "success": bool(succ), "score": float(succ)}
                          for t in range(5)]
                task_results[f"{env}-{i}"] = {"trials": trials}
            rows.append({"model": model, "agent_type": agent, "environment": env,
                         "level": level, "Tool Verbosity": "workflow",
                         "Task Results": task_results})
    pd.DataFrame(rows).to_json(path, orient="records", lines=True)


def test_pipeline_runs_and_writes_outputs(tmp_path):
    cache = tmp_path / "reports.jsonl"
    _make_reports(cache)
    outdir = tmp_path / "results"
    # task_filter=False: synthetic IDs aren't in the canonical registry
    result = run_pipeline(cache_path=cache, output_dir=outdir, frac=0.25,
                          protect_max=30, seed=1, task_filter=False)

    assert (outdir / "manifest" / "corral_mini_tasks.json").exists()
    assert (outdir / "report" / "fidelity_report.md").exists()
    assert (outdir / "figures" / "score_delta_bars_seeded.png").exists()
    assert (outdir / "figures" / "strategy_scatter.png").exists()
    manifest = json.loads((outdir / "manifest" / "corral_mini_tasks.json").read_text())
    # afm (3 items) is a small env -> protected, kept whole
    assert manifest["scopes"]["afm-L1"]["kept"] == 3
    # spectra (80 items) is large -> subsampled
    assert 0 < manifest["scopes"]["spectra-L1"]["kept"] < 80
    # overall budget lands near 25%
    assert abs(manifest["summary"]["keep_fraction"] - 0.25) < 0.07
    assert "passed" in result
