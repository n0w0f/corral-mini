import json
from pathlib import Path

from corral_mini.newrun import load_new_run


def _make_run(root: Path):
    """Minimal new-run tree: retro/level_1/{react,toolcalling}/*-workflow.json."""
    for agent_dir in ("react", "toolcalling"):
        d = root / "retrosynthesis" / "level_1" / agent_dir
        d.mkdir(parents=True)
        succ = agent_dir == "react"
        task_results = {
            f"make_{i}_lvl1": {"trials": [
                {"trial_id": t, "success": succ, "score": float(succ)} for t in range(5)
            ]} for i in range(1, 4)
        }
        (d / f"retro-l1-{agent_dir}-workflow.json").write_text(
            json.dumps({"metrics": {}, "task_results": task_results}))


def test_load_new_run_flattens_to_long(tmp_path):
    _make_run(tmp_path)
    long = load_new_run(tmp_path, model_label="m")
    assert set(long["scope"].unique()) == {"retro-L1"}
    assert set(long["agent"].unique()) == {"react", "tool_calling"}
    assert long["system"].nunique() == 2
    # 2 agents x 3 tasks x 5 trials
    assert len(long) == 30
    assert long["item_id"].nunique() == 3
