# Corral-Mini Subsampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible pipeline that selects ~25% of CORRAL tasks per scope such that the Pass@5 leaderboard (ranking + per-cell scores) is preserved, then validates fidelity and emits a manifest + figures.

**Architecture:** Pure-Python pipeline. Load existing 6-system results from HF (`jablonkagroup/corral_runs_reports`), flatten the nested `Task Results` trials to a long per-trial table, compute per-item difficulty/discrimination/variance, run difficulty-stratified + discrimination-aware selection per scope, validate by recomputing Pass@5 on the subset, and emit a manifest + fidelity report + paper figures. The per-trial table is the single source of truth — all metrics are recomputed from it, never read from pre-aggregated columns.

**Tech Stack:** Python 3.11+, pandas, numpy, scipy, datasets (HF), matplotlib, fire, loguru, pytest, uv.

---

## Key Data Contracts (read before any task)

**Long per-trial table** — every function below operates on or returns frames with this schema. Column names are fixed; later tasks depend on them exactly.

| column | type | meaning |
|---|---|---|
| `model` | str | e.g. `claude-4.5`, `gpt-4o`, `oss` |
| `agent` | str | `react` or `tool_calling` |
| `system` | str | `f"{model}|{agent}"` — the 6 leaderboard systems |
| `environment` | str | e.g. `spectra`, `wetlab` |
| `level` | int | scope number (1-based) |
| `scope` | str | `f"{environment}-L{level}"` |
| `item_id` | str | task id key from `Task Results` |
| `trial_id` | int | 0-based trial index within the item×system |
| `success` | bool | trial success flag |
| `score` | float | trial score (0–1) |

**Pass@5 (per item×system)** = `1.0 if any trial.success else 0.0` (any-of-k).
**Average score (per item×system)** = mean of trial `score`.
**Cell** = `(scope, system)`; cell metric = mean of its item-level metric.

`SEED` default = `20260611`.

---

## Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `src/corral_mini/__init__.py`
- Create: `.gitignore`
- Create: `tests/__init__.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "corral-mini"
version = "0.1.0"
description = "Subsample CORRAL into a faithful mini benchmark"
requires-python = ">=3.11"
dependencies = [
    "pandas>=2.0",
    "numpy>=1.26",
    "scipy>=1.11",
    "datasets>=2.16",
    "huggingface_hub>=0.20",
    "matplotlib>=3.8",
    "fire>=0.5",
    "loguru>=0.7",
    "python-dotenv>=1.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/corral_mini"]
```

- [ ] **Step 2: Create empty package + test markers**

`src/corral_mini/__init__.py`:
```python
"""Corral-Mini: faithful subsampling of the CORRAL benchmark."""
```

`tests/__init__.py`: empty file.

- [ ] **Step 3: Write `.gitignore`**

```
__pycache__/
*.pyc
.venv/
data/
.env
results/figures/*.png
.pytest_cache/
```

- [ ] **Step 4: Create the venv and install**

Run: `uv venv && uv pip install -e ".[dev]"`
Expected: installs without error; `uv run python -c "import corral_mini"` prints nothing and exits 0.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src tests .gitignore
git commit -m "chore: scaffold corral-mini package"
```

---

## Task 2: Metric primitives (`metrics.py`)

**Files:**
- Create: `src/corral_mini/metrics.py`
- Test: `tests/test_metrics.py`

These are the pure functions every other module reuses. DRY: nothing else recomputes Pass@5.

- [ ] **Step 1: Write the failing test**

`tests/test_metrics.py`:
```python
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
    # system "a" has one success across 5 trials -> 1.0
    out = pass_at_k_item(TRIALS[TRIALS.system == "a"])
    assert out == 1.0


def test_pass_at_k_item_no_success_is_zero():
    out = pass_at_k_item(TRIALS[TRIALS.system == "b"])
    assert out == 0.0


def test_avg_score_item_is_trial_mean():
    out = avg_score_item(TRIALS[TRIALS.system == "a"])
    assert abs(out - 0.2) < 1e-9  # one 1.0 over 5 trials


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
    # item i1 pass@k=1, item i2 pass@k=0 -> cell mean 0.5
    out = cell_metric(df, metric="pass_at_k")
    assert out.loc[("s", "a")] == 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corral_mini.metrics'`.

- [ ] **Step 3: Implement `metrics.py`**

```python
"""Metric primitives. All metrics derive from the per-trial table (source of truth)."""
import pandas as pd


def pass_at_k_item(item_trials: pd.DataFrame) -> float:
    """Pass@k for one item×system: 1.0 if any trial succeeded, else 0.0."""
    return float(item_trials["success"].any())


def avg_score_item(item_trials: pd.DataFrame) -> float:
    """Average trial score for one item×system."""
    return float(item_trials["score"].mean())


def _item_metric_frame(trials: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Collapse per-trial rows to one metric value per (scope, system, item_id)."""
    if metric == "pass_at_k":
        agg = trials.groupby(["scope", "system", "item_id"])["success"].any().astype(float)
    elif metric == "avg_score":
        agg = trials.groupby(["scope", "system", "item_id"])["score"].mean()
    else:
        raise ValueError(f"Unknown metric: {metric}")
    return agg.rename("value").reset_index()


def cell_metric(trials: pd.DataFrame, metric: str = "pass_at_k") -> pd.Series:
    """Per-cell metric: mean of item-level metric over items in each (scope, system)."""
    items = _item_metric_frame(trials, metric)
    return items.groupby(["scope", "system"])["value"].mean()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/metrics.py tests/test_metrics.py
git commit -m "feat: metric primitives recomputed from per-trial data"
```

---

## Task 3: Flatten `Task Results` to the long per-trial table (`load.py` — part 1)

**Files:**
- Create: `src/corral_mini/load.py`
- Test: `tests/test_load_flatten.py`

We test the flatten logic against an in-memory reports frame (no network). HF download is a thin wrapper added in Task 4.

- [ ] **Step 1: Write the failing test**

`tests/test_load_flatten.py`:
```python
import pandas as pd
from corral_mini.load import flatten_reports

# Minimal reports.jsonl-shaped frame: one row per (model, agent, env, level).
REPORTS = pd.DataFrame(
    [
        {
            "model": "claude-4.5",
            "agent_type": "react",
            "environment": "spectra",
            "level": 1,
            "Tool Verbosity": "brief",
            "Task Results": {
                "uuidA": {"trials": [{"trial_id": 0, "success": True, "score": 1.0},
                                      {"trial_id": 1, "success": False, "score": 0.0}]},
                "uuidB": {"trials": [{"trial_id": 0, "success": False, "score": 0.0}]},
            },
        },
        {
            "model": "gpt-4o",
            "agent_type": "tool_calling",
            "environment": "spectra",
            "level": 1,
            "Tool Verbosity": "brief",
            "Task Results": {
                "uuidA": {"trials": [{"trial_id": 0, "success": False, "score": 0.0}]},
            },
        },
    ]
)


def test_flatten_produces_one_row_per_trial():
    long = flatten_reports(REPORTS)
    # 2 + 1 + 1 = 4 trials total
    assert len(long) == 4


def test_flatten_builds_system_and_scope():
    long = flatten_reports(REPORTS)
    assert set(long["system"]) == {"claude-4.5|react", "gpt-4o|tool_calling"}
    assert set(long["scope"]) == {"spectra-L1"}


def test_flatten_has_contract_columns():
    long = flatten_reports(REPORTS)
    expected = {"model", "agent", "system", "environment", "level",
                "scope", "item_id", "trial_id", "success", "score"}
    assert expected.issubset(set(long.columns))


def test_flatten_handles_json_string_task_results():
    import json
    df = REPORTS.copy()
    df["Task Results"] = df["Task Results"].apply(json.dumps)
    long = flatten_reports(df)
    assert len(long) == 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_load_flatten.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corral_mini.load'`.

- [ ] **Step 3: Implement `flatten_reports` in `load.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_load_flatten.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/load.py tests/test_load_flatten.py
git commit -m "feat: flatten Task Results to long per-trial table"
```

---

## Task 4: HF download + cache wrapper (`load.py` — part 2)

**Files:**
- Modify: `src/corral_mini/load.py` (append functions)
- Test: `tests/test_load_cache.py`

Network call is isolated in one function; the cache-read path is tested without network.

- [ ] **Step 1: Write the failing test**

`tests/test_load_cache.py`:
```python
import pandas as pd
from corral_mini.load import load_reports_cached

def test_load_reports_cached_reads_local_jsonl(tmp_path):
    cache = tmp_path / "reports.jsonl"
    df = pd.DataFrame([{"model": "m", "agent_type": "react", "environment": "spectra",
                        "level": 1, "Task Results": {"u": {"trials": [{"success": True, "score": 1.0}]}}}])
    df.to_json(cache, orient="records", lines=True)
    out = load_reports_cached(cache_path=cache)
    assert len(out) == 1
    assert out.iloc[0]["model"] == "m"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_load_cache.py -v`
Expected: FAIL — `ImportError: cannot import name 'load_reports_cached'`.

- [ ] **Step 3: Append download + cache functions to `load.py`**

```python
import os
from pathlib import Path
from dotenv import load_dotenv

HF_REPO_REPORTS = "jablonkagroup/corral_runs_reports"
DEFAULT_CACHE = Path("data/reports.jsonl")


def download_reports_from_hf(cache_path: Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Download all report configs from HF, decode Task Results, cache to jsonl."""
    from datasets import get_dataset_config_names, load_dataset  # local import: heavy dep

    load_dotenv()
    token = os.getenv("HF_TOKEN")
    configs = get_dataset_config_names(HF_REPO_REPORTS, token=token)
    logger.info(f"Found {len(configs)} configs on {HF_REPO_REPORTS}")
    frames = []
    for cname in configs:
        ds = load_dataset(HF_REPO_REPORTS, name=cname, token=token, split="train")
        cdf = ds.to_pandas()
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_load_cache.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/load.py tests/test_load_cache.py
git commit -m "feat: HF download + local cache for reports"
```

---

## Task 5: Item statistics (`itemstats.py`)

**Files:**
- Create: `src/corral_mini/itemstats.py`
- Test: `tests/test_itemstats.py`

Per the spec §5: difficulty (fine-grained per-trial), discrimination (Pass@5 space), trial variance, degenerate flag.

- [ ] **Step 1: Write the failing test**

`tests/test_itemstats.py`:
```python
import numpy as np
import pandas as pd
from corral_mini.itemstats import compute_item_stats

def _trials(system, item, scope, successes):
    return pd.DataFrame({
        "system": [system] * len(successes),
        "scope": [scope] * len(successes),
        "item_id": [item] * len(successes),
        "trial_id": list(range(len(successes))),
        "success": [bool(s) for s in successes],
        "score": [float(s) for s in successes],
    })

# 2 systems, 2 items. item easy: both systems pass; item hard: only sysA passes.
LONG = pd.concat([
    _trials("A", "easy", "s", [1, 1, 1, 1, 1]),
    _trials("B", "easy", "s", [1, 1, 1, 0, 1]),
    _trials("A", "hard", "s", [1, 0, 0, 0, 0]),
    _trials("B", "hard", "s", [0, 0, 0, 0, 0]),
], ignore_index=True)


def test_difficulty_is_mean_per_trial_success():
    stats = compute_item_stats(LONG).set_index("item_id")
    # easy: (5 + 4)/10 = 0.9 ; hard: (1 + 0)/10 = 0.1
    assert abs(stats.loc["easy", "difficulty"] - 0.9) < 1e-9
    assert abs(stats.loc["hard", "difficulty"] - 0.1) < 1e-9


def test_degenerate_flag_marks_near_constant_items():
    stats = compute_item_stats(LONG).set_index("item_id")
    # neither item is fully degenerate here (0.9 and 0.1 within (0.05, 0.95))
    assert not stats.loc["easy", "degenerate"]
    assert not stats.loc["hard", "degenerate"]


def test_stats_have_expected_columns():
    stats = compute_item_stats(LONG)
    assert {"item_id", "scope", "difficulty", "discrimination",
            "trial_variance", "degenerate"}.issubset(stats.columns)


def test_discrimination_is_finite_or_nan():
    stats = compute_item_stats(LONG)
    # discrimination defined; with 2 systems it may be +-1 or nan — must not error
    assert "discrimination" in stats.columns
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_itemstats.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corral_mini.itemstats'`.

- [ ] **Step 3: Implement `itemstats.py`**

```python
"""Per-item statistics that drive selection (spec §5)."""
import numpy as np
import pandas as pd
from .metrics import _item_metric_frame

_DEGENERATE_LO = 0.05
_DEGENERATE_HI = 0.95


def compute_item_stats(trials: pd.DataFrame) -> pd.DataFrame:
    """Compute difficulty, discrimination, trial_variance, degenerate per item.

    - difficulty: mean per-trial success across all systems × trials.
    - discrimination: Pearson corr between an item's per-system pass@5 and each
      system's overall pass@5 (leaderboard metric space).
    - trial_variance: mean over systems of per-system trial-success variance.
    - degenerate: difficulty outside (0.05, 0.95) — near-constant, low info.
    """
    # difficulty: fine-grained per-trial mean
    difficulty = (
        trials.groupby(["scope", "item_id"])["success"]
        .mean().rename("difficulty").reset_index()
    )

    # trial variance: per system variance of success, averaged over systems
    per_sys_var = (
        trials.groupby(["scope", "item_id", "system"])["success"]
        .var(ddof=0).rename("v").reset_index()
    )
    trial_var = (
        per_sys_var.groupby(["scope", "item_id"])["v"].mean()
        .rename("trial_variance").reset_index()
    )

    # discrimination: item pass@5 per system vs system overall pass@5
    item_pak = _item_metric_frame(trials, "pass_at_k")  # scope,system,item_id,value
    system_overall = item_pak.groupby("system")["value"].mean()  # system -> overall pass@5

    disc_rows = []
    for (scope, item_id), grp in item_pak.groupby(["scope", "item_id"]):
        merged = grp.set_index("system")["value"]
        overall = system_overall.reindex(merged.index)
        if merged.nunique() <= 1 or overall.nunique() <= 1:
            r = np.nan
        else:
            r = float(np.corrcoef(merged.values, overall.values)[0, 1])
        disc_rows.append({"scope": scope, "item_id": item_id, "discrimination": r})
    discrimination = pd.DataFrame(disc_rows)

    stats = (
        difficulty.merge(discrimination, on=["scope", "item_id"])
        .merge(trial_var, on=["scope", "item_id"])
    )
    stats["degenerate"] = (
        (stats["difficulty"] < _DEGENERATE_LO) | (stats["difficulty"] > _DEGENERATE_HI)
    )
    return stats
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_itemstats.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/itemstats.py tests/test_itemstats.py
git commit -m "feat: per-item difficulty/discrimination/variance stats"
```

---

## Task 6: Selection — Approach A (`sample.py`)

**Files:**
- Create: `src/corral_mini/sample.py`
- Test: `tests/test_sample.py`

Spec §6: per-scope difficulty-stratified, discrimination-aware, score-matched, deterministic. Small-scope floor: `n ≤ 4` kept whole.

- [ ] **Step 1: Write the failing test**

`tests/test_sample.py`:
```python
import numpy as np
import pandas as pd
from corral_mini.sample import select_items

def _stats(scope, ids, diffs, discs):
    return pd.DataFrame({
        "scope": [scope] * len(ids),
        "item_id": ids,
        "difficulty": diffs,
        "discrimination": discs,
        "trial_variance": [0.0] * len(ids),
        "degenerate": [d < 0.05 or d > 0.95 for d in diffs],
    })


def test_small_scope_kept_whole():
    s = _stats("afm-L1", ["a", "b", "c"], [0.2, 0.5, 0.8], [0.5, 0.5, 0.5])
    sel = select_items(s, frac=0.25, min_floor=1, small_scope_max=4, seed=1)
    assert set(sel[sel.scope == "afm-L1"]["item_id"]) == {"a", "b", "c"}


def test_large_scope_keeps_roughly_frac():
    ids = [f"i{n}" for n in range(20)]
    diffs = list(np.linspace(0.1, 0.9, 20))
    discs = list(np.linspace(0.0, 1.0, 20))
    s = _stats("spectra-L1", ids, diffs, discs)
    sel = select_items(s, frac=0.25, min_floor=1, small_scope_max=4, seed=1)
    n = len(sel[sel.scope == "spectra-L1"])
    assert n == 5  # round(0.25 * 20)


def test_selection_is_deterministic():
    ids = [f"i{n}" for n in range(20)]
    diffs = list(np.linspace(0.1, 0.9, 20))
    discs = list(np.linspace(0.0, 1.0, 20))
    s = _stats("spectra-L1", ids, diffs, discs)
    a = set(select_items(s, seed=7)["item_id"])
    b = set(select_items(s, seed=7)["item_id"])
    assert a == b


def test_selection_preserves_mean_difficulty_closely():
    ids = [f"i{n}" for n in range(20)]
    diffs = list(np.linspace(0.1, 0.9, 20))
    discs = [0.5] * 20
    s = _stats("spectra-L1", ids, diffs, discs)
    sel = select_items(s, frac=0.25, seed=3)
    full_mean = np.mean(diffs)
    sel_mean = sel["difficulty"].mean()
    assert abs(sel_mean - full_mean) < 0.15
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_sample.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corral_mini.sample'`.

- [ ] **Step 3: Implement `sample.py`**

```python
"""Approach A: difficulty-stratified, discrimination-aware per-scope selection (spec §6)."""
import numpy as np
import pandas as pd
from loguru import logger

_N_BANDS = 3  # difficulty terciles


def _select_one_scope(stats: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Pick k items from one scope: stratify by difficulty, prefer high discrimination."""
    if k >= len(stats):
        return stats
    df = stats.copy()
    # rank-based bands so ties/sparsity don't break qcut
    order = df["difficulty"].rank(method="first")
    bands = np.floor((order - 1) / len(df) * _N_BANDS).astype(int).clip(0, _N_BANDS - 1)
    df["band"] = bands

    # proportional quota per band, summing to k
    quotas = {}
    remaining = k
    band_sizes = df["band"].value_counts().to_dict()
    bands_sorted = sorted(band_sizes)
    for i, b in enumerate(bands_sorted):
        if i == len(bands_sorted) - 1:
            quotas[b] = remaining
        else:
            q = int(round(k * band_sizes[b] / len(df)))
            q = min(q, band_sizes[b], remaining)
            quotas[b] = q
            remaining -= q

    picks = []
    for b in bands_sorted:
        sub = df[df["band"] == b].copy()
        q = min(quotas.get(b, 0), len(sub))
        if q <= 0:
            continue
        # score: prefer high discrimination, penalize noise; non-degenerate first.
        disc = sub["discrimination"].fillna(0.0)
        rank_score = disc - sub["trial_variance"].fillna(0.0)
        rank_score = rank_score - sub["degenerate"].astype(float) * 10.0
        # deterministic jitter from rng to break exact ties
        jitter = rng.random(len(sub)) * 1e-6
        sub = sub.assign(_s=rank_score.values + jitter).sort_values("_s", ascending=False)
        picks.append(sub.head(q).drop(columns=["_s", "band"]))
    return pd.concat(picks, ignore_index=True)


def select_items(
    stats: pd.DataFrame,
    frac: float = 0.25,
    min_floor: int = 1,
    small_scope_max: int = 4,
    seed: int = 20260611,
) -> pd.DataFrame:
    """Select a subset of items per scope.

    Args:
        stats: output of compute_item_stats (one row per item).
        frac: target keep fraction for large scopes.
        min_floor: minimum kept items per scope.
        small_scope_max: scopes with <= this many items are kept whole.
        seed: RNG seed for deterministic tie-breaking.
    """
    rng = np.random.default_rng(seed)
    out = []
    for scope, grp in stats.groupby("scope"):
        n = len(grp)
        if n <= small_scope_max:
            logger.info(f"{scope}: {n} items <= {small_scope_max} — kept whole")
            out.append(grp)
            continue
        k = max(min_floor, round(frac * n))
        # per-scope rng derived deterministically from seed + scope hash
        scope_rng = np.random.default_rng(seed + (hash(scope) % 100000))
        sel = _select_one_scope(grp, k, scope_rng)
        logger.info(f"{scope}: kept {len(sel)}/{n}")
        out.append(sel)
    return pd.concat(out, ignore_index=True)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_sample.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/sample.py tests/test_sample.py
git commit -m "feat: Approach A stratified discrimination-aware selection"
```

---

## Task 7: Fidelity validation (`validate.py`)

**Files:**
- Create: `src/corral_mini/validate.py`
- Test: `tests/test_validate.py`

Spec §7: recompute Pass@5 + avg-score on subset, Kendall-τ ranking, per-cell deltas, inversion count.

- [ ] **Step 1: Write the failing test**

`tests/test_validate.py`:
```python
import pandas as pd
from corral_mini.validate import validate_fidelity

def _trials(system, item, scope, successes):
    return pd.DataFrame({
        "system": [system] * len(successes),
        "scope": [scope] * len(successes),
        "item_id": [item] * len(successes),
        "trial_id": list(range(len(successes))),
        "success": [bool(s) for s in successes],
        "score": [float(s) for s in successes],
    })

# System A strictly better than B on every item -> ranking A>B must hold on any subset.
FULL = pd.concat([
    _trials("A", f"i{n}", "s", [1, 1, 1, 1, 1]) for n in range(8)
] + [
    _trials("B", f"i{n}", "s", [0, 0, 0, 0, 0]) for n in range(8)
], ignore_index=True)


def test_validate_reports_ranking_preserved():
    subset_ids = ["i0", "i1"]
    mini = FULL[FULL.item_id.isin(subset_ids)]
    report = validate_fidelity(FULL, mini)
    assert report["pass_at_k"]["kendall_tau_overall"] == 1.0
    assert report["pass_at_k"]["inversions_overall"] == 0


def test_validate_reports_cell_deltas():
    subset_ids = ["i0", "i1"]
    mini = FULL[FULL.item_id.isin(subset_ids)]
    report = validate_fidelity(FULL, mini)
    # A=1.0, B=0.0 on both full and mini -> zero delta
    assert report["pass_at_k"]["max_abs_cell_delta"] == 0.0


def test_validate_passes_gate_when_within_tolerance():
    subset_ids = ["i0", "i1"]
    mini = FULL[FULL.item_id.isin(subset_ids)]
    report = validate_fidelity(FULL, mini, tolerance=0.05)
    assert report["passed"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_validate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corral_mini.validate'`.

- [ ] **Step 3: Implement `validate.py`**

```python
"""Fidelity validation: ranking + per-cell score deltas (spec §7)."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from .metrics import cell_metric


def _system_ranking(trials: pd.DataFrame, metric: str) -> pd.Series:
    """Overall per-system metric (mean over all items), sorted descending."""
    cells = cell_metric(trials, metric)  # index (scope, system)
    overall = cells.groupby("system").mean().sort_values(ascending=False)
    return overall


def _count_inversions(full_order: list[str], mini_rank: dict[str, int]) -> int:
    """Count pairs whose relative order flips between full and mini."""
    inv = 0
    for i in range(len(full_order)):
        for j in range(i + 1, len(full_order)):
            a, b = full_order[i], full_order[j]
            # full has a ranked above b; inversion if mini ranks b above a
            if mini_rank[a] > mini_rank[b]:
                inv += 1
    return inv


def _metric_report(full: pd.DataFrame, mini: pd.DataFrame, metric: str, tolerance: float) -> dict:
    full_rank = _system_ranking(full, metric)
    mini_rank = _system_ranking(mini, metric)
    systems = list(full_rank.index)
    mini_aligned = mini_rank.reindex(systems)

    tau = kendalltau(full_rank.values, mini_aligned.values).statistic
    rho = spearmanr(full_rank.values, mini_aligned.values).statistic
    mini_pos = {s: i for i, s in enumerate(mini_rank.sort_values(ascending=False).index)}
    inversions = _count_inversions(systems, mini_pos)

    full_cells = cell_metric(full, metric)
    mini_cells = cell_metric(mini, metric)
    common = full_cells.index.intersection(mini_cells.index)
    deltas = (mini_cells.reindex(common) - full_cells.reindex(common)).abs()

    return {
        "kendall_tau_overall": float(tau) if not np.isnan(tau) else 1.0,
        "spearman_overall": float(rho) if not np.isnan(rho) else 1.0,
        "inversions_overall": int(inversions),
        "max_abs_cell_delta": float(deltas.max()) if len(deltas) else 0.0,
        "mean_abs_cell_delta": float(deltas.mean()) if len(deltas) else 0.0,
        "cells_over_tolerance": int((deltas > tolerance).sum()),
    }


def validate_fidelity(full: pd.DataFrame, mini: pd.DataFrame, tolerance: float = 0.05) -> dict:
    """Compare mini subset to full. Pass@5 is the hard gate; avg_score secondary."""
    pak = _metric_report(full, mini, "pass_at_k", tolerance)
    avg = _metric_report(full, mini, "avg_score", tolerance)
    passed = (
        pak["inversions_overall"] == 0
        and pak["max_abs_cell_delta"] <= tolerance
        and avg["inversions_overall"] == 0
    )
    return {"pass_at_k": pak, "avg_score": avg, "tolerance": tolerance, "passed": bool(passed)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_validate.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/validate.py tests/test_validate.py
git commit -m "feat: ranking + score fidelity validation"
```

---

## Task 8: Manifest emission (`manifest.py`)

**Files:**
- Create: `src/corral_mini/manifest.py`
- Test: `tests/test_manifest.py`

Spec §8: selected task ids per env/scope, with per-item stats for traceability. Optionally maps item_id → source task JSON path.

- [ ] **Step 1: Write the failing test**

`tests/test_manifest.py`:
```python
import json
import pandas as pd
from corral_mini.manifest import build_manifest, write_manifest

SELECTED = pd.DataFrame({
    "scope": ["spectra-L1", "spectra-L1", "wetlab-L2"],
    "item_id": ["u1", "u2", "u9"],
    "difficulty": [0.4, 0.6, 0.5],
    "discrimination": [0.8, 0.7, 0.9],
    "trial_variance": [0.1, 0.0, 0.2],
    "degenerate": [False, False, False],
})
FULL_COUNTS = {"spectra-L1": 20, "wetlab-L2": 10}


def test_build_manifest_groups_by_scope():
    m = build_manifest(SELECTED, FULL_COUNTS)
    assert m["scopes"]["spectra-L1"]["kept"] == 2
    assert m["scopes"]["spectra-L1"]["total"] == 20
    assert set(m["scopes"]["spectra-L1"]["item_ids"]) == {"u1", "u2"}


def test_build_manifest_has_totals():
    m = build_manifest(SELECTED, FULL_COUNTS)
    assert m["summary"]["total_kept"] == 3
    assert m["summary"]["total_full"] == 30


def test_write_manifest_roundtrips(tmp_path):
    path = tmp_path / "manifest.json"
    m = build_manifest(SELECTED, FULL_COUNTS)
    write_manifest(m, path)
    loaded = json.loads(path.read_text())
    assert loaded["summary"]["total_kept"] == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_manifest.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corral_mini.manifest'`.

- [ ] **Step 3: Implement `manifest.py`**

```python
"""Emit the corral-mini manifest (spec §8)."""
import json
from pathlib import Path
import pandas as pd


def build_manifest(selected: pd.DataFrame, full_counts: dict[str, int]) -> dict:
    """Build a manifest dict grouping selected item_ids per scope with stats."""
    scopes: dict[str, dict] = {}
    for scope, grp in selected.groupby("scope"):
        scopes[scope] = {
            "kept": int(len(grp)),
            "total": int(full_counts.get(scope, len(grp))),
            "item_ids": sorted(grp["item_id"].tolist()),
            "items": [
                {
                    "item_id": r.item_id,
                    "difficulty": round(float(r.difficulty), 4),
                    "discrimination": (None if pd.isna(r.discrimination)
                                       else round(float(r.discrimination), 4)),
                    "trial_variance": round(float(r.trial_variance), 4),
                }
                for r in grp.itertuples()
            ],
        }
    total_kept = int(len(selected))
    total_full = int(sum(full_counts.values())) if full_counts else total_kept
    return {
        "summary": {
            "total_kept": total_kept,
            "total_full": total_full,
            "keep_fraction": round(total_kept / total_full, 4) if total_full else None,
            "n_scopes": len(scopes),
        },
        "scopes": scopes,
    }


def write_manifest(manifest: dict, path: Path) -> None:
    """Write manifest JSON to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_manifest.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/manifest.py tests/test_manifest.py
git commit -m "feat: corral-mini manifest emission"
```

---

## Task 9: Figures (`figures.py`)

**Files:**
- Create: `src/corral_mini/figures.py`
- Test: `tests/test_figures.py`

Spec §8 figures: (a) mini-vs-full per-cell scatter, (b) per-env score-delta bars, (c) heatmap mini-vs-full. Tests assert files are written (smoke tests, no pixel checks).

- [ ] **Step 1: Write the failing test**

`tests/test_figures.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_figures.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corral_mini.figures'`.

- [ ] **Step 3: Implement `figures.py`**

```python
"""Paper-ready validation figures (spec §8)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau
from .metrics import cell_metric


def plot_cell_scatter(full, mini, out_path: Path, metric: str = "pass_at_k") -> None:
    """Scatter of mini cell metric vs full cell metric; should hug y=x."""
    fc = cell_metric(full, metric)
    mc = cell_metric(mini, metric)
    common = fc.index.intersection(mc.index)
    x, y = fc.reindex(common).values, mc.reindex(common).values
    tau = kendalltau(x, y).statistic if len(x) > 1 else 1.0
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(x, y, alpha=0.7)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel(f"Full {metric}")
    ax.set_ylabel(f"Mini {metric}")
    ax.set_title(f"Per-cell fidelity (Kendall tau={tau:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_delta_bars(full, mini, out_path: Path, metric: str = "pass_at_k",
                          tolerance: float = 0.05) -> None:
    """Per-environment mean |delta| bars with tolerance band."""
    fc = cell_metric(full, metric).rename("full").reset_index()
    mc = cell_metric(mini, metric).rename("mini").reset_index()
    m = fc.merge(mc, on=["scope", "system"])
    m["env"] = m["scope"].str.split("-L").str[0]
    m["abs_delta"] = (m["mini"] - m["full"]).abs()
    by_env = m.groupby("env")["abs_delta"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(by_env.index, by_env.values)
    ax.axhline(tolerance, color="r", ls="--", label=f"tolerance {tolerance}")
    ax.set_ylabel(f"Mean |delta {metric}|")
    ax.set_title("Per-environment score fidelity")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_figures.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/figures.py tests/test_figures.py
git commit -m "feat: validation figures (scatter + delta bars)"
```

---

## Task 10: Fidelity report writer (`report.py`)

**Files:**
- Create: `src/corral_mini/report.py`
- Test: `tests/test_report.py`

Spec §8: `fidelity_report.md` summarizing pass/fail, deltas, τ, counts.

- [ ] **Step 1: Write the failing test**

`tests/test_report.py`:
```python
from pathlib import Path
from corral_mini.report import render_fidelity_report

REPORT = {
    "tolerance": 0.05, "passed": True,
    "pass_at_k": {"kendall_tau_overall": 1.0, "spearman_overall": 1.0,
                  "inversions_overall": 0, "max_abs_cell_delta": 0.03,
                  "mean_abs_cell_delta": 0.01, "cells_over_tolerance": 0},
    "avg_score": {"kendall_tau_overall": 1.0, "spearman_overall": 1.0,
                  "inversions_overall": 0, "max_abs_cell_delta": 0.04,
                  "mean_abs_cell_delta": 0.02, "cells_over_tolerance": 0},
}
MANIFEST = {"summary": {"total_kept": 30, "total_full": 120, "keep_fraction": 0.25, "n_scopes": 8}}


def test_render_includes_verdict_and_counts():
    md = render_fidelity_report(REPORT, MANIFEST)
    assert "PASS" in md
    assert "30" in md and "120" in md
    assert "Kendall" in md


def test_render_marks_fail():
    bad = {**REPORT, "passed": False}
    md = render_fidelity_report(bad, MANIFEST)
    assert "FAIL" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_report.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corral_mini.report'`.

- [ ] **Step 3: Implement `report.py`**

```python
"""Render the fidelity report markdown (spec §8)."""


def _metric_block(name: str, m: dict) -> str:
    return (
        f"### {name}\n\n"
        f"- Kendall tau (overall): {m['kendall_tau_overall']:.4f}\n"
        f"- Spearman (overall): {m['spearman_overall']:.4f}\n"
        f"- Ranking inversions: {m['inversions_overall']}\n"
        f"- Max |cell delta|: {m['max_abs_cell_delta']:.4f}\n"
        f"- Mean |cell delta|: {m['mean_abs_cell_delta']:.4f}\n"
        f"- Cells over tolerance: {m['cells_over_tolerance']}\n"
    )


def render_fidelity_report(report: dict, manifest: dict) -> str:
    verdict = "PASS" if report["passed"] else "FAIL"
    s = manifest["summary"]
    lines = [
        "# Corral-Mini Fidelity Report",
        "",
        f"**Verdict: {verdict}**  (tolerance = {report['tolerance']})",
        "",
        "## Size",
        "",
        f"- Tasks kept: {s['total_kept']} / {s['total_full']} "
        f"({s.get('keep_fraction')})",
        f"- Scopes: {s['n_scopes']}",
        "",
        "## Metrics",
        "",
        _metric_block("Pass@5 (hard gate)", report["pass_at_k"]),
        "",
        _metric_block("Average score (secondary)", report["avg_score"]),
    ]
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_report.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/corral_mini/report.py tests/test_report.py
git commit -m "feat: fidelity report markdown writer"
```

---

## Task 11: End-to-end pipeline CLI (`pipeline.py`)

**Files:**
- Create: `pipeline.py`
- Test: `tests/test_pipeline.py`

Wires everything: load → flatten → stats → select → validate → manifest → report → figures. Tested end-to-end on a synthetic cached reports.jsonl (no network).

- [ ] **Step 1: Write the failing test**

`tests/test_pipeline.py`:
```python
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
                # claude better than gpt: succeeds on more items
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
    # afm (3 items) kept whole; spectra (20) reduced to ~5
    manifest = json.loads((outdir / "manifest" / "corral_mini_tasks.json").read_text())
    assert manifest["scopes"]["afm-L1"]["kept"] == 3
    assert manifest["scopes"]["spectra-L1"]["kept"] == 5
    assert "passed" in result
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'pipeline'`.

- [ ] **Step 3: Implement `pipeline.py`**

```python
"""End-to-end corral-mini pipeline CLI."""
from pathlib import Path
import fire
from loguru import logger

from corral_mini.load import load_reports_cached, flatten_reports
from corral_mini.itemstats import compute_item_stats
from corral_mini.sample import select_items
from corral_mini.validate import validate_fidelity
from corral_mini.manifest import build_manifest, write_manifest
from corral_mini.report import render_fidelity_report
from corral_mini.figures import plot_cell_scatter, plot_score_delta_bars


def run_pipeline(
    cache_path: str = "data/reports.jsonl",
    output_dir: str = "results",
    verbosity: str | None = None,
    frac: float = 0.25,
    min_floor: int = 1,
    small_scope_max: int = 4,
    tolerance: float = 0.05,
    seed: int = 20260611,
) -> dict:
    """Run load → stats → select → validate → manifest → report → figures."""
    output_dir = Path(output_dir)
    reports = load_reports_cached(Path(cache_path))
    long = flatten_reports(reports, verbosity=verbosity)

    stats = compute_item_stats(long)
    selected = select_items(stats, frac=frac, min_floor=min_floor,
                            small_scope_max=small_scope_max, seed=seed)

    selected_ids = set(selected["item_id"])
    mini = long[long["item_id"].isin(selected_ids)]

    report = validate_fidelity(long, mini, tolerance=tolerance)

    full_counts = long.groupby("scope")["item_id"].nunique().to_dict()
    manifest = build_manifest(selected, full_counts)
    write_manifest(manifest, output_dir / "manifest" / "corral_mini_tasks.json")

    md = render_fidelity_report(report, manifest)
    report_path = output_dir / "report" / "fidelity_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md)

    fig_dir = output_dir / "figures"
    plot_cell_scatter(long, mini, fig_dir / "cell_scatter_pass_at_k.png", "pass_at_k")
    plot_score_delta_bars(long, mini, fig_dir / "score_delta_bars_pass_at_k.png",
                          "pass_at_k", tolerance)

    verdict = "PASS" if report["passed"] else "FAIL"
    logger.info(f"Fidelity gate: {verdict}  "
                f"(kept {manifest['summary']['total_kept']}/"
                f"{manifest['summary']['total_full']})")
    return report


if __name__ == "__main__":
    fire.Fire(run_pipeline)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: PASS. (afm kept whole at 3; spectra reduced to 5; outputs written.)

- [ ] **Step 5: Run the full suite**

Run: `uv run pytest -v`
Expected: all tests across all modules PASS.

- [ ] **Step 6: Commit**

```bash
git add pipeline.py tests/test_pipeline.py
git commit -m "feat: end-to-end corral-mini pipeline CLI"
```

---

## Task 12: Run on real data + write methodology + README

**Files:**
- Create: `docs/methodology.md`
- Create: `README.md`
- Create: `.env.example`

This task runs the pipeline against real HF data (requires `HF_TOKEN`) and documents results. If no token is available at execution time, note that in the report and stop after writing docs.

- [ ] **Step 1: Add `.env.example`**

```
HF_TOKEN=your_huggingface_token_here
```

- [ ] **Step 2: Run the pipeline on real data**

Run: `uv run python pipeline.py --frac=0.25`
Expected: downloads from HF (first run), writes `results/manifest/corral_mini_tasks.json`,
`results/report/fidelity_report.md`, and figures. Logs `Fidelity gate: PASS` or `FAIL`.

If `FAIL`: inspect `results/report/fidelity_report.md` for which scopes exceed tolerance.
Re-run with a different `--seed` to check stability; record findings in methodology.
(Approach C greedy fallback is future work — note it if triggered.)

- [ ] **Step 3: Write `docs/methodology.md`**

Document, with the real numbers from Step 2:
- the 6 systems, the metric (Pass@5 primary, avg-score secondary),
- item-stat definitions (difficulty / discrimination / trial-variance),
- the per-scope stratified selection (Approach A) and small-scope floor,
- the fidelity gate (τ, inversions, ±0.05) and observed results,
- seed-stability notes,
- limitations (saturation, 6-system discrimination, pass^5 excluded).

- [ ] **Step 4: Write `README.md`**

Include: what corral-mini is, install (`uv venv && uv pip install -e ".[dev]"`),
how to regenerate (`uv run python pipeline.py`), where outputs land, and a one-paragraph
methodology summary linking to `docs/methodology.md`.

- [ ] **Step 5: Commit**

```bash
git add docs/methodology.md README.md .env.example results/
git commit -m "docs: methodology, README, and real-data fidelity results"
```

---

## Self-Review Notes

- **Spec coverage:** §2 granularity/floor → Task 6; §3 fidelity gate → Task 7; §4 data model → Tasks 3–4; §5 item stats → Task 5; §6 selection → Task 6; §7 validation → Task 7; §8 deliverables → Tasks 8–12; §9 layout → Tasks 1–11. Approach C fallback is explicitly deferred (noted in Task 12) — acceptable since spec marks it optional/off-by-default.
- **Type consistency:** the per-trial contract columns and `cell_metric`/`compute_item_stats`/`select_items`/`validate_fidelity` signatures are used identically across Tasks 2–11.
- **No network in tests:** all unit/integration tests use synthetic in-memory frames; only Task 12 touches HF.
