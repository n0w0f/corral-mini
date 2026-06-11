"""Load CORRAL results and flatten to the long per-trial table."""
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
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


HF_REPO_REPORTS = "jablonkagroup/corral_runs_reports"
DEFAULT_CACHE = Path("data/reports.jsonl")


def download_reports_from_hf(cache_path: Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Download all report parquet files from HF, decode Task Results, cache to jsonl.

    The reports dataset stores one parquet per ``model-environment`` config. We read
    each parquet directly with pandas rather than ``datasets.load_dataset`` because the
    shards have inconsistent Arrow schemas (e.g. a column typed ``int64`` in one shard
    and ``null`` in another), which makes ``load_dataset`` fail on schema unification.
    Reading per-file and concatenating in pandas sidesteps that.
    """
    from huggingface_hub import HfApi, hf_hub_download  # local import: heavy dep

    load_dotenv()
    token = os.getenv("HF_TOKEN")
    api = HfApi()
    files = api.list_repo_files(HF_REPO_REPORTS, repo_type="dataset", token=token)
    parquet_files = sorted(f for f in files if f.endswith(".parquet"))
    logger.info(f"Found {len(parquet_files)} parquet files on {HF_REPO_REPORTS}")

    frames = []
    for pf in parquet_files:
        local = hf_hub_download(HF_REPO_REPORTS, pf, repo_type="dataset", token=token)
        cdf = pd.read_parquet(local)
        if "Task Results" in cdf.columns:
            cdf["Task Results"] = cdf["Task Results"].apply(
                lambda v: json.loads(v) if isinstance(v, str) else v
            )
        frames.append(cdf)
    combined = pd.concat(frames, ignore_index=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_json(cache_path, orient="records", lines=True, force_ascii=False)
    logger.success(f"Cached {len(combined):,} rows to {cache_path}")
    return combined


def load_reports_cached(cache_path: Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Load cached reports.jsonl, downloading first if absent."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        logger.warning(f"{cache_path} missing — downloading from HF")
        return download_reports_from_hf(cache_path)
    return pd.read_json(cache_path, lines=True)
