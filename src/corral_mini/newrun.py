"""Load a fresh single-model benchmark run (directory of ``*-workflow.json``).

Used to validate corral-mini against an **unseen** system: a model that was not
among the 6 systems the subset was selected from. The run is graded at task
granularity, matching the corral-mini registry, so its task IDs slot directly
into the same long per-trial table the rest of the pipeline uses.
"""
import glob
import json
from pathlib import Path

import pandas as pd
from loguru import logger

# directory-name -> canonical environment name used in the registry/scopes
_ENV_DIR = {
    "spectra_elucidation": "spectra",
    "retrosynthesis": "retro",
    "wetlab": "wetlab",
}


def load_new_run(reports_dir: str | Path, model_label: str = "deepseek.v3.2") -> pd.DataFrame:
    """Flatten a directory of ``<env>/level_<k>/<agent>/*-workflow.json`` summaries.

    Returns a long per-trial DataFrame with the same columns as
    ``flatten_reports`` (model, agent, system, environment, level, scope,
    item_id, trial_id, success, score), so it can be concatenated or compared
    against the original data directly.
    """
    reports_dir = Path(reports_dir)
    rows: list[dict] = []
    for jf in sorted(glob.glob(str(reports_dir / "*/level_*/*/*-workflow.json"))):
        p = Path(jf)
        agent_dir = p.parent.name          # 'react' | 'toolcalling'
        level = int(p.parent.parent.name.rsplit("_", 1)[1])
        env_dir = p.parent.parent.parent.name
        env = _ENV_DIR.get(env_dir, env_dir)
        agent = "react" if agent_dir == "react" else "tool_calling"
        scope = f"{env}-L{level}"
        data = json.loads(p.read_text())
        for item_id, task in data.get("task_results", {}).items():
            for i, trial in enumerate(task.get("trials", [])):
                rows.append({
                    "model": model_label,
                    "agent": agent,
                    "system": f"{model_label}|{agent}",
                    "environment": env,
                    "level": level,
                    "scope": scope,
                    "item_id": item_id,
                    "trial_id": int(trial.get("trial_id", i)),
                    "success": bool(trial.get("success", False)),
                    "score": float(trial.get("score", 0.0)),
                })
    long = pd.DataFrame(rows)
    logger.info(f"Loaded new run '{model_label}': {len(long):,} trial rows, "
                f"{long['item_id'].nunique()} task items, "
                f"{long['scope'].nunique()} scopes, {long['system'].nunique()} systems")
    return long
