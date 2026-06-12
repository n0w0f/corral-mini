# Corral-Mini

A faithful ~50% subsample of the [CORRAL](https://huggingface.co/datasets/jablonkagroup/corral_runs_reports)
agentic-science benchmark. Corral-mini is built to **preserve the leaderboard** —
the ranking of systems and their per-environment scores — at roughly half the
evaluation cost.

Corral-mini operates at **task granularity** (whole tasks, not their decomposed
subtasks). The canonical task set — sourced from each environment's `tasks_json`
definitions — is **115 tasks** across 8 environments; see
[`src/corral_mini/data/task_registry.json`](src/corral_mini/data/task_registry.json).

## What it does

Given the per-trial results of the 6 reference systems (3 models × 2 agent types)
on the full benchmark, the pipeline:

1. **Loads** the results from HuggingFace, flattens the nested `Task Results`
   into one row per trial, and **filters to the canonical 115 tasks**.
2. **Scores each task** by difficulty, discrimination, and trial-variance.
3. **Selects ~50%** of tasks: the 5 small environments (afm, catalyst, md, ml,
   resistor — 21 tasks total) are kept whole; the 3 large ones (spectra, wetlab,
   retro — 94 tasks) absorb the cut via difficulty-stratified random sampling so
   the benchmark-level budget lands near 50%.
4. **Validates fidelity**: ranking preserved (Kendall τ, zero inversions, overall
   and per-environment) and per-environment scores within a size-aware 2σ
   tolerance.
5. **Emits** a task manifest, a fidelity report, and paper-ready figures.

On the real data (workflow verbosity, default seed) corral-mini keeps **58/115
tasks (50.4%)** with **Kendall τ = 1.0, zero ranking inversions**, and a mean
per-environment Pass@5 delta of **0.041** (passes the full gate on 7/10 seeds).

### Out-of-sample check (new model)

`deepseek.v3.2` — a model **not** among the 6 selection systems — was benchmarked
on the full task set of the 3 large environments. Scoring only the corral-mini
subset (37/94 large-env tasks) **preserves the react-vs-tool_calling ranking on
both metrics (Kendall τ = 1.00)**, with a mean per-environment Pass@5 delta of
**0.048**. See [`results/report/deepseek_full_vs_mini.md`](results/report/deepseek_full_vs_mini.md)
and `results/figures/deepseek_full_vs_mini.png`. Regenerate with
`python -m corral_mini.compare_cli`.

## Install

```bash
uv venv && uv pip install -e ".[dev]"
```

## Regenerate the benchmark

```bash
# Downloads results from HF on first run (needs HF access; see .env.example),
# caches to data/reports.jsonl, then runs the full pipeline at task granularity.
uv run python pipeline.py --frac=0.50
```

Useful flags:

| flag | default | meaning |
|---|---|---|
| `--verbosity` | `workflow` | tool-verbosity condition (`brief`/`workflow`/`comprehensive`) |
| `--frac` | `0.50` | benchmark-level keep fraction |
| `--protect_max` | `10` | environments with ≤ this many tasks are kept whole (covers all 5 small envs) |
| `--min_env_keep` | `protect_max` | per-env floor: every kept large env reaches this size before leftover budget is shared by size |
| `--method` | `random` | `random` (Approach B, default) or `discrimination` (Approach A) |
| `--tolerance` | `0.05` | base per-env score tolerance floor (2σ band applied on top) |
| `--seed` | `20260611` | RNG seed (selection is fully reproducible) |
| `--task_filter` | `True` | restrict to the canonical 115-task registry (set `False` only for synthetic inputs) |

## Outputs

```
results/
├── manifest/corral_mini_tasks.json   # selected task IDs per scope + per-item stats
├── report/fidelity_report.md         # verdict, ranking, score deltas
└── figures/                          # see below
```

The manifest is the core artifact: `scopes[<env-Lk>].item_ids` lists the selected
task IDs for each environment/scope, with per-item difficulty/discrimination for
traceability.

**Figures** (`results/figures/`):

| file | shows |
|---|---|
| `score_delta_bars_seeded.png` | **headline result** — seed-averaged per-env \|Δ\| (mean ± std over 10 seeds) vs each env's own size-aware tolerance |
| `strategy_scatter.png` | **why this method** — fidelity per scope×system pair, one facet per strategy; global-uniform (τ=0.70) worst, stratified-B (τ=0.91) best |
| `score_heatmaps.png` | **same picture, lighter sampling** — mean Pass@5 per scope × system, full vs mini side by side on a shared 0–1 scale; `·` marks mini cells with n<5 kept |
| `tolerance_distribution.png` | **how the gate scales** — the size-aware 2σ tolerance used per environment |
| `deepseek_full_vs_mini.png` | **out-of-sample check** — full vs mini Pass@5 / Average Score per env × agent for an unseen model; ranking preserved (τ=1.00) |

Figures use the [lama-aesthetics](https://github.com/lamalab-org/lama-aesthetics)
publication style.

## Methodology

The full reasoning — metrics, the fidelity criterion, design decisions, and
limitations — is in [`docs/methodology-and-concepts.md`](docs/methodology-and-concepts.md).
The design spec (including the real-data revisions) is under
[`docs/superpowers/specs/`](docs/superpowers/specs/).

In brief: corral-mini works at **task granularity** (the 115-task canonical
registry, not the ~900 decomposed subtasks). Each task is run 5× (Pass@5 is the
headline metric). Selection uses difficulty-stratified **random** sampling
(unbiased for per-system scores) rather than discrimination-aware sampling (which
preserves ranking but inflates score spread). At only 115 tasks, a 25% target
would leave large environments with 2–3 tasks — too few for a stable Pass@5 — so
the benchmark-level target is **~50%** with all 5 small environments kept whole.
The fidelity gate is statistically honest: a flat ±0.05 per-pair tolerance is
unachievable for a binary metric at this sample size, so the gate checks ranking
plus **per-environment** scores within a **size-aware 2σ** band.

## Tests

```bash
uv run pytest -q
```
