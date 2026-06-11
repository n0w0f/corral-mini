# Corral-Mini

A faithful ~25% subsample of the [CORRAL](https://huggingface.co/datasets/jablonkagroup/corral_runs_reports)
agentic-science benchmark. Corral-mini is built to **preserve the leaderboard** —
the ranking of systems and their per-environment scores — at roughly a quarter of
the evaluation cost.

## What it does

Given the per-trial results of the 6 reference systems (3 models × 2 agent types)
on the full benchmark, the pipeline:

1. **Loads** the results from HuggingFace and flattens the nested `Task Results`
   into one row per trial.
2. **Scores each item** by difficulty, discrimination, and trial-variance.
3. **Selects ~25%** of tasks: small environments are kept whole; large ones
   (spectra, wetlab, retro) absorb the cut via difficulty-stratified random
   sampling so the benchmark-level budget lands at 25%.
4. **Validates fidelity**: ranking preserved (Kendall τ, zero inversions, overall
   and per-environment) and per-environment scores within a size-aware 2σ
   tolerance.
5. **Emits** a task manifest, a fidelity report, and paper-ready figures.

On the real data (workflow verbosity, default seed) corral-mini keeps **225/901
tasks (25.0%)** with **Kendall τ = 1.0, zero ranking inversions**, and a mean
per-environment Pass@5 delta of **0.015** (passes the full gate on 8/10 seeds).

## Install

```bash
uv venv && uv pip install -e ".[dev]"
```

## Regenerate the benchmark

```bash
# Downloads results from HF on first run (needs HF access; see .env.example),
# caches to data/reports.jsonl, then runs the full pipeline.
uv run python pipeline.py --frac=0.25
```

Useful flags:

| flag | default | meaning |
|---|---|---|
| `--verbosity` | `workflow` | tool-verbosity condition (`brief`/`workflow`/`comprehensive`) |
| `--frac` | `0.25` | benchmark-level keep fraction |
| `--protect_max` | `30` | environments with ≤ this many items are kept whole |
| `--min_env_keep` | `protect_max` | per-env floor: every kept large env reaches this size before leftover budget is shared by size |
| `--method` | `random` | `random` (Approach B, default) or `discrimination` (Approach A) |
| `--tolerance` | `0.05` | base per-env score tolerance floor (2σ band applied on top) |
| `--seed` | `20260611` | RNG seed (selection is fully reproducible) |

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
| `cell_scatter_pass_at_k.png` | mini vs full Pass@5 per scope×system pair, colored by score level, sized by kept-n |
| `score_delta_bars_pass_at_k.png` | per-env mean \|Δ\| vs each env's own size-aware tolerance (protected envs hatched) |
| `score_delta_bars_seeded.png` | seed-averaged per-env \|Δ\| (mean ± std over 10 seeds) vs tolerance |
| `score_change_heatmap_abs.png` | Δ mean Pass@5 (points) per scope × system; `·` marks n<5 cells |
| `score_change_heatmap_pct.png` | relative % change (use the absolute version — % explodes on tiny base scores) |
| `difficulty_distribution.png` | difficulty terciles + full-mean vs kept-mean (largest subsampled scope) |
| `tolerance_distribution.png` | the size-aware 2σ tolerance used per environment |
| `strategy_comparison.png` | global-uniform vs within-scope uniform vs stratified-random (B) vs discrimination (A) on fidelity metrics |
| `strategy_scatter.png` | fidelity per scope×system pair, one facet per strategy — global-uniform (τ=0.70) is worst, stratified-B (τ=0.91) best |

Figures use the [lama-aesthetics](https://github.com/lamalab-org/lama-aesthetics)
publication style.

## Methodology

The full reasoning — metrics, the fidelity criterion, design decisions, and
limitations — is in [`docs/methodology-and-concepts.md`](docs/methodology-and-concepts.md).
The design spec (including the real-data revisions) is under
[`docs/superpowers/specs/`](docs/superpowers/specs/).

In brief: each task is run 5× (Pass@5 is the headline metric). Selection uses
difficulty-stratified **random** sampling (unbiased for per-system scores) rather
than discrimination-aware sampling (which preserves ranking but inflates score
spread). The fidelity gate is statistically honest: a flat ±0.05 per-pair
tolerance is unachievable for a binary metric at this sample size, so the gate
checks ranking plus **per-environment** scores within a **size-aware 2σ** band.

## Tests

```bash
uv run pytest -q
```
