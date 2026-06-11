import json
from pathlib import Path
import pandas as pd
from pipeline import run_pipeline


def _make_reports(path: Path):
    """Two systems, two scopes, enough items to exercise selection."""
    rows = []
    for model, agent in [("claude-4.5", "react"), ("gpt-4o", "react")]:
        for env, level, n_items in [("spectra", 1, 20), ("afm", 1, 3)]:
            task_results = {}
            for i in range(n_items):
                succ = (i % 2 == 0) if model == "claude-4.5" else (i % 4 == 0)
                trials = [{"trial_id": t, "success": bool(succ), "score": float(succ)}
                          for t in range(5)]
                task_results[f"{env}-{i}"] = {"trials": trials}
            rows.append({"model": model, "agent_type": agent, "environment": env,
                         "level": level, "Tool Verbosity": "brief",
                         "Task Results": task_results})
    pd.DataFrame(rows).to_json(path, orient="records", lines=True)


def test_pipeline_runs_and_writes_outputs(tmp_path):
    cache = tmp_path / "reports.jsonl"
    _make_reports(cache)
    outdir = tmp_path / "results"
    result = run_pipeline(cache_path=cache, output_dir=outdir, frac=0.25, seed=1)

    assert (outdir / "manifest" / "corral_mini_tasks.json").exists()
    assert (outdir / "report" / "fidelity_report.md").exists()
    assert (outdir / "figures" / "cell_scatter_pass_at_k.png").exists()
    manifest = json.loads((outdir / "manifest" / "corral_mini_tasks.json").read_text())
    assert manifest["scopes"]["afm-L1"]["kept"] == 3
    assert manifest["scopes"]["spectra-L1"]["kept"] == 5
    assert "passed" in result
