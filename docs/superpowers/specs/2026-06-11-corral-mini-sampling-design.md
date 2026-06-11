# Corral-Mini: Subsampling Methodology — Design Spec

**Date:** 2026-06-11
**Status:** Revised after real-data validation (see §0)
**Author:** brainstorming session

## 0. Revision — Real-Data Findings (2026-06-11)

The original design (Approach A, flat 25% per scope, per-cell ±0.05 gate) was
implemented and run against the real dataset (`workflow` verbosity, 6 systems,
901 scope×item pairs). Three findings forced revisions, recorded here for
provenance. The sections below have been updated to match; this section
explains *why*.

1. **Approach A inflated score spread.** Discrimination-aware selection prefers
   items where strong systems pass and weak ones fail, which preserved ranking
   (τ=1.0) but pushed strong systems up and weak ones down (overall Pass@5
   deltas up to ±0.19). **Decision:** switch the default to **Approach B**
   (difficulty-stratified *random*, no discrimination preference), which is
   unbiased for per-system scores. Empirically B gave τ=1.0 and roughly half
   the per-env score error of A. Approach A is retained as an optional mode.

2. **The flat per-cell ±0.05 gate is statistically impossible at 25%.** Pass@5
   is binary per item; a cell with n≈14 kept items has binomial SE≈0.13 at
   p=0.5, so a ±0.05 per-cell tolerance fails on noise alone regardless of
   method. **Decision:** the score gate operates at the **environment** level
   (not per scope×system cell), with a **size-aware tolerance**
   `tol_env = max(0.05, 2*sqrt(0.25 / n_kept_env))  (2-sigma)`. Per-cell deltas are still
   reported as diagnostics, just not gated.

3. **Tiny environments cannot be subsampled at all.** afm/ml/md/catalyst have
   so few items that any cut makes their score pure noise. **Decision:** fix the
   **25% budget at the benchmark level** and protect small environments
   (≤ `protect_max` items, default 30) by keeping them whole; the entire cut is
   absorbed by the large environments (retro, wetlab, spectra). On the real data
   this protects 117 items across 5 envs and lands at exactly 25% overall
   (224–225 / 901), with only ~2/48 env×system cells exceeding the size-aware
   tolerance.

The canonical verbosity is **`workflow`** (the data ships brief / workflow /
comprehensive; one is chosen per §2, others available via flag).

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
- **Target size:** **25% at the benchmark level** (overall budget), not a flat
  25% per scope.
- **Small-environment protection:** environments whose total item count is
  ≤ `protect_max` (default **30**) are **kept whole** (on real data: ml=15,
  md=19, catalyst=24, afm=29, resistor=30).
- **Floor-first budget for large environments:** the 25% cut is absorbed by the
  **large environments** (retro=124, wetlab=220, spectra=440), but not by a flat
  fraction — that would push a large env *below* the protection level (the old
  rule cut retro 124→17, smaller than a protected env, which is incoherent).
  Instead every kept large env is first granted a **floor** of `min_env_keep`
  items (default = `protect_max` = 30), so **no kept environment ends up smaller
  than a protected one**; the **leftover** budget is then spread proportionally
  to environment size. On real data: retro→33, wetlab→35, spectra→40 (exactly
  25% overall). The per-environment target is split across that env's scopes
  proportionally (largest-remainder), so the floor is an *environment*-level
  guarantee, not per-scope. **Fallback:** if the floors exceed the available
  budget (aggressive `frac`), the remaining budget is split proportionally
  instead (an equalized, lowered floor) so no env starves.
- **Reproducible & seeded:** the manifest is regenerable; selection is
  deterministic given a seed (stable SHA-256 hash, not Python's randomized
  `hash()`).
- **Does not overfit to the current 3 models:** the default selection
  (Approach B) is difficulty-stratified **random** — it does not fit to these
  6 systems at all. Approach A (discrimination-aware) and C (greedy) are
  optional modes, more model-dependent, off by default.

## 3. Success Criteria (Fidelity Gate)

Validated empirically by recomputing metrics on the mini set vs. full.

| Check | Gate | Criterion |
|---|---|---|
| **Ranking (Pass@5)** | hard | Preserved at **overall** and **per-environment** level: Kendall-τ ≈ 1, **0 inversions** among the 6 systems (near-ties with full-score gap <0.02 exempt) |
| **Per-environment score (Pass@5)** | hard | Each env×system mean within **size-aware tolerance** `tol_env = max(0.05, 2*sqrt(0.25 / n_kept_env))  (2-sigma)` |
| **Per-cell score (scope×system)** | report only | Reported as a diagnostic; **not gated** (binary-Pass@5 binomial noise dominates at 25%) |
| **Average score** | secondary | Ranking preserved (τ ≈ 1) — guards against Pass@5 saturation fragility |
| **Pass^5** | report only | Reported for transparency; not optimized against (too noisy at 5 trials) |

Scores are aggregated **item-weighted within an environment** (so a 440-item
env and a 15-item env are each measured on their own items; the per-env results
are then what the gate checks). Robustness: repeat across seeds and report
the variation of τ and per-env deltas.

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

## 6. Selection

### Budget allocation (benchmark-level 25%, floor-first)

1. Compute total scope×item pairs `N` and budget `B = round(0.25 × N)`.
2. Environments with total items ≤ `protect_max` (default 30) are **kept
   whole**; their items count against `B`. Remaining budget
   `R = B − protected_count`.
3. Each large environment is granted a **floor** of `min(size, min_env_keep)`
   items (`min_env_keep` defaults to `protect_max`).
4. The **leftover** `R − Σ floors` is distributed proportionally to environment
   size; each env's target is capped at its size.
5. Each env target is split across that env's scopes proportionally
   (largest-remainder rounding) to give per-scope keep-counts.
6. **Fallback:** if `Σ floors > R`, split `R` proportionally to size instead
   (equalized lowered floor) so the benchmark total is respected.

### Approach B — difficulty-stratified random (DEFAULT)

For each subsampled scope, with its allocated per-scope keep-count `k`:

1. Stratify items into difficulty terciles on `d_i` (rank-based bands).
2. Allocate `k` proportionally across bands.
3. Within each band, pick items **uniformly at random** (seeded). No
   discrimination preference → unbiased per-system scores.
4. Deterministic given seed (stable SHA-256 per scope).

### Approach A — discrimination-aware (OPTIONAL mode)

As above, but within bands rank by `r_i − v_i − 10·[degenerate]` instead of
random. Preserves ranking strongly but inflates score spread (§0.1); use only
when corral-mini is treated purely as a ranking benchmark.

### Approach C — greedy (OPTIONAL fallback)

If an environment fails the gate, a greedy forward-selection pass minimizing
per-env fidelity error directly. Off by default; logged when triggered; most
model-dependent.

## 7. Validation

- Recompute Pass@5 (and average-score, Pass^5) on the mini set, aggregated
  **item-weighted within environment**.
- **Ranking (hard):** Kendall-τ & Spearman, mini vs full, at **overall** and
  **per-environment** level; explicit inversion count among the 6 systems
  (near-ties with full-score gap <0.02 exempt).
- **Per-env score (hard):** env×system deltas vs size-aware tolerance
  `max(0.05, 2*sqrt(0.25 / n_kept_env))` (2-sigma).
- **Per-cell score (diagnostic):** scope×system delta table; reported, not
  gated.
- **Robustness:** repeat across N seeds; report variation of τ and per-env
  deltas.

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
