# Corral-Mini: Subsampling Methodology — Design Spec

**Date:** 2026-06-11
**Status:** Approved for planning
**Author:** brainstorming session

## 1. Problem & Goal

The CORRAL benchmark contains 9 environments, several with multiple
levels/scopes, each scope holding many tasks. Each task is run **5 times**
(pass@5). The full benchmark is expensive to run.

**Goal:** build a reproducible pipeline + methodology that selects ~25% of
tasks ("corral-mini") such that the **reported leaderboard does not change** —
neither the ranking of systems nor their per-cell scores (within tolerance).

The selection is driven by the existing results of **3 models × 2 agent types
= 6 systems** from `jablonkagroup/corral_runs_reports`.

## 2. Scope & Constraints

- **Granularity:** question-level sampling *within every scope*. All
  environments and scopes are retained; we pick the best subset of questions
  inside each scope (full coverage of the task taxonomy preserved).
- **Target size:** ~25% of tasks overall.
- **Small-scope floor:** scopes with `n ≤ 4` items are kept whole (afm levels,
  samplemath, catalyst, ml, corral_md). The 25% target applies to large scopes
  (spectra L1/L2 = 20 each, wetlab levels = 10, retro levels = 8, resistor = 6)
  and to the overall budget.
- **Reproducible & seeded:** the manifest is regenerable; selection is
  deterministic given a seed.
- **Does not overfit to the current 3 models:** selection uses difficulty +
  discrimination, not direct greedy fit to these systems (greedy is an optional
  fallback only).

## 3. Success Criteria (Fidelity Gate)

Validated empirically by recomputing metrics on the mini set vs. full.

| Metric | Gate | Criterion |
|---|---|---|
| **Pass@5** | hard | Ranking preserved (Kendall-τ ≈ 1, **0 inversions** among the 6 systems) **and** per-cell (env×scope×system) mean within **±0.05** |
| **Average score** | secondary | Ranking preserved (τ ≈ 1) — guards against pass@5 saturation fragility |
| **Pass^5** | report only | Reported for transparency; not optimized against (too noisy at 5 trials) |

Ranking checked at three levels: overall, per-environment, per-scope.
Robustness: repeat across seeds to show stability.

## 4. Data Model

Source: `jablonkagroup/corral_runs_reports` (HF). The nested `Task Results`
column is `{task_id: {trials: [{trial_id, score, success, surrendered, ...}]}}`.

Flatten to a long table:
`(model, agent, verbosity, env, scope, item_id, trial_id, score, success)`.

Join `item_id` to the full task JSONs under
`../../corral/tasks/<env>/environments/<scope>/tasks_json/*.json`
(via the `uuid`/`id` field) so the manifest can reference concrete task files.

Verbosity: default to one canonical verbosity for the headline tables; exposed
as a pipeline flag.

## 5. Item Statistics (selection signal)

Per `item_id`, aggregating over the 6 systems:

- **difficulty `d_i`** — mean **per-trial** success across all systems × 5
  trials (fine-grained: an item passed 3/5 contributes 0.6, not binarized).
  Uses all ~30 trial-outcomes per item.
- **discrimination `r_i`** — correlation between each system's **per-item
  pass@5** and its **overall pass@5** (computed in leaderboard metric space, so
  it directly protects reported ranking).
- **trial variance `v_i`** — outcome flip-rate across the 5 runs; noisy items
  flagged so selection can prefer stable + discriminative items.
- **degenerate flags** — `d_i ≈ 0` or `d_i ≈ 1` items carry ~zero ranking
  information; eligible to drop first.

## 6. Selection — Approach A (stratified + discrimination-aware)

For each scope independently:

1. `k = max(min_floor, round(0.25 × n))`; scopes with `n ≤ 4` kept whole.
2. Stratify items into difficulty bands (terciles/quartiles on `d_i`).
3. Within bands, rank by discrimination `r_i` (down-weight high-variance
   `v_i`) and select proportionally so the kept set's **Pass@5 mean matches
   the scope's full Pass@5 mean** (score protection) while favoring
   high-discrimination items (ranking protection).
4. Deterministic given seed.

**Optional fallback (Approach C):** if validation finds any scope failing the
±0.05 / inversion gate, run a greedy forward-selection tightening pass on
*only* the failing scopes, minimizing the fidelity error directly. Off by
default; logged when triggered.

## 7. Validation

- Recompute Pass@5 (and average-score, Pass^5) per system on mini set.
- **Ranking:** Kendall-τ & Spearman, mini vs full — overall / per-env /
  per-scope; explicit inversion count among the 6 systems.
- **Scores:** per-cell delta table; assert ≤ ±0.05 (Pass@5); report max/mean.
- **Robustness:** repeat across N seeds; report variance of deltas & τ.
- Failing cells are reported (and optionally trigger §6 fallback).

## 8. Deliverables

- **`results/manifest/corral_mini_tasks.json`** — selected task IDs per
  env/scope (the core deliverable), with per-item stats for traceability.
- **`results/report/fidelity_report.md`** — pass/fail, deltas, τ, final counts
  (full → mini per env/scope).
- **`results/figures/`** — paper-ready: (a) mini-vs-full per-cell scatter
  hugging y=x with τ annotation; (b) per-env score-delta bars with ±0.05 band;
  (c) the shared heatmap regenerated on mini, side-by-side with full.
- **`docs/methodology.md`** — written methodology.

## 9. Repo Layout

```
corral-mini/
├── README.md
├── pyproject.toml                 # pandas, numpy, scipy, datasets, matplotlib, fire, loguru
├── src/corral_mini/
│   ├── load.py                    # HF results + full task JSONs
│   ├── itemstats.py               # difficulty / discrimination / variance
│   ├── sample.py                  # Approach A (+ optional C fallback)
│   ├── validate.py                # ranking + score fidelity
│   ├── manifest.py                # emit selected task IDs
│   └── figures.py                 # validation plots
├── pipeline.py                    # load → stats → sample → validate → figures → manifest
├── data/                          # cached reports.jsonl (gitignored)
├── results/{manifest,report,figures}/
└── docs/methodology.md
```

Data flow: HF `corral_runs_reports` → flatten `Task Results` to long form →
join with full task JSONs → item stats → select → validate → figures +
manifest.

## 10. Out of Scope (YAGNI)

- Full Bayesian IRT fit as the primary criterion (6 systems too few to justify;
  borrow only the discrimination idea). The repo's existing IRT infra remains an
  optional later upgrade.
- Re-running any model. We only re-aggregate existing trial results.
- Pass^5 as a hard gate.
