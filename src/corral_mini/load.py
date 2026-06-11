"""Load CORRAL results and flatten to the long per-trial table."""
import json
import pandas as pd
from loguru import logger

_VERBOSITY_COL = "Tool Verbosity"


def flatten_reports(reports: pd.DataFrame, verbosity: str | None = None) -> pd.DataFrame:
    """Flatten the nested `Task Results` column into one row per trial.

    Args:
        reports: DataFrame with columns model, agent_type, environment, level,
            and `Task Results` ({item_id: {"trials": [{trial_id, success, score}]}}).
        verbosity: if set, keep only rows whose `Tool Verbosity` matches.

    Returns:
        Long per-trial DataFrame following the data contract.
    """
    df = reports
    if verbosity is not None and _VERBOSITY_COL in df.columns:
        df = df[df[_VERBOSITY_COL] == verbosity]

    rows: list[dict] = []
    for rec in df.to_dict(orient="records"):
        task_results = rec.get("Task Results")
        if isinstance(task_results, str):
            task_results = json.loads(task_results)
        if not task_results:
            continue
        model = rec["model"]
        agent = rec["agent_type"]
        environment = rec["environment"]
        level = int(rec["level"])
        for item_id, task_data in task_results.items():
            for i, trial in enumerate(task_data.get("trials", [])):
                rows.append(
                    {
                        "model": model,
                        "agent": agent,
                        "system": f"{model}|{agent}",
                        "environment": environment,
                        "level": level,
                        "scope": f"{environment}-L{level}",
                        "item_id": item_id,
                        "trial_id": int(trial.get("trial_id", i)),
                        "success": bool(trial.get("success", False)),
                        "score": float(trial.get("score", 0.0)),
                    }
                )
    long = pd.DataFrame(rows)
    logger.info(f"Flattened to {len(long):,} trial rows "
                f"({long['item_id'].nunique()} items, {long['system'].nunique()} systems)")
    return long
