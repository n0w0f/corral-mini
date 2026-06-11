# Corral-Mini: Methodology and Concepts

**Status:** methodology document (pre-results). Describes the design and the
expected validation procedure. No empirical numbers are reported here because
the pipeline has not yet been run on real data.

**Audience:** researchers and reviewers who need to understand, evaluate, and
defend the corral-mini subsampling approach.

---

## 1. Problem statement

CORRAL is a multi-environment agentic benchmark: 9 environments, several with
multiple levels (scopes), each scope holding many tasks (questions). Every task
is executed **5 times** and scored with **Pass@5**. Running the full benchmark
for a single system is expensive; running it for many candidate systems during
development is prohibitive.

The goal of corral-mini is to select a **~25%** subset of CORRAL's tasks that is
**faithful**: a system's standing computed on the mini set should match its
standing on the full set. Concretely, "faithful" is operationalized against the
existing results of **6 systems** (3 models × 2 agent types: ReAct and
tool-calling) drawn from `jablonkagroup/corral_runs_reports`. The subset is
faithful when, recomputed on the mini set, those 6 systems produce:

1. the **same ranking** (no inversions), and
2. **per-cell scores** that match the full-set scores within a tight tolerance.

There is an inherent tension. Cutting tasks reduces cost but increases
measurement variance and risks distorting the leaderboard: dropping the wrong
items can collapse the gap between two systems, flip a close pair, or shift a
cell's mean past tolerance. The methodology is built around resolving this
tension explicitly — selecting items that carry the most *ranking-relevant
information* while preserving each scope's *score distribution*, rather than
sampling blindly.

A key honesty constraint: preserving the leaderboard for the **current** 6
systems is a *proxy* for preserving it for *future* systems. We cannot directly
optimize against systems we have not run. The design therefore deliberately
avoids overfitting to the current six (see §5–§7).

---

## 2. Key concepts and definitions

- **Environment** — a top-level CORRAL task family (e.g. `spectra`, `wetlab`,
  `retrosynthesis`, `afm`). There are 9.
- **Scope / level** — a sub-partition of an environment (e.g. `spectra-L1`,
  `wetlab-L3`). Selection runs *per scope*; the full task taxonomy is preserved
  because every scope is retained.
- **Task / item** — a single question, identified by `item_id` (the task id key
  from the nested results). "Item" is used in the psychometric sense below.
- **Trial** — one of the 5 executions of a task by a given system, with a
  boolean `success` and a continuous `score ∈ [0,1]`.
- **System** — a `model | agent` pair (e.g. `claude-4.5 | react`). The 6 systems
  are the units that get ranked on the leaderboard.
- **Cell** — a `(scope, system)` pair. A cell's metric is the mean over that
  scope's items of the item-level metric. Cells are the granularity at which
  score fidelity is asserted.
- **Difficulty `d_i`** — for item *i*, the mean per-trial success across all
  systems and all trials. Fine-grained: an item passed on 3 of 5 trials by one
  system contributes 0.6 (not 0/1). With 6 systems × 5 trials this averages ~30
  outcomes per item.
- **Discrimination `r_i`** — the correlation between an item's per-system Pass@5
  and each system's overall Pass@5. High `r_i` means the item *separates* strong
  from weak systems, i.e. it carries ranking information.
- **Trial variance `v_i`** — the within-system flip-rate across the 5 trials,
  averaged over systems. High `v_i` flags noisy items whose measured value is
  unstable.
- **Degenerate item** — an item with `d_i` near 0 or near 1 (outside
  `(0.05, 0.95)`). Everyone fails it or everyone passes it; it carries ~zero
  ranking information and is eligible to drop first.

**Connection to measurement theory.** Difficulty and discrimination are the two
classical item parameters of **Classical Test Theory (CTT)** and **Item Response
Theory (IRT)**. In IRT, an item's discrimination is the slope of its
characteristic curve and its difficulty is the ability level at which a 50%
success probability is reached. The repository contains IRT infrastructure, but
corral-mini deliberately uses a **lighter, empirical** estimator instead of a
full Bayesian IRT fit. The reason is the **number of systems**: with only 6
"respondents," a latent-ability IRT model is badly under-determined — its
posteriors would be wide and the fitted item parameters fragile. Empirical
difficulty (a mean) and empirical discrimination (a correlation, computed
directly in the leaderboard's Pass@5 space) are stable, interpretable, and tied
to exactly the quantity we must protect. Full IRT remains an optional later
upgrade, not the primary criterion.

---

## 3. Metrics and the fidelity criterion

Three metrics are computed; they play different roles.

| Metric | Role | Definition |
|---|---|---|
| **Pass@5** | primary, **hard gate** | per item×system: `1.0` if any of the 5 trials succeeded, else `0.0`; per cell: mean over items |
| **Average score** | secondary ranking gate | per item×system: mean of the 5 trial `score`s; per cell: mean over items |
| **Pass^5** | report only | fraction of items where *all* 5 trials succeed |

**Pass@5 — the hard gate.** The mini set must, on Pass@5:
- preserve the ranking of all 6 systems with **0 inversions** (Kendall-τ ≈ 1),
  checked at three levels — overall, per-environment, and per-scope; and
- keep every **per-cell mean within ±0.05** of the full-set value.

**Average score — secondary ranking gate.** Pass@5 can *saturate*: when a system
solves most items at least once, its Pass@5 approaches 1.0 and compresses, so the
margin between strong systems shrinks toward zero and becomes fragile — a single
dropped item can flip a near-tie. Average score does not saturate the same way
(it integrates partial and multi-trial information), so requiring the average-score
ranking to *also* be preserved guards against selections that pass the Pass@5
ranking only because the margins are razor-thin. Average score is a ranking gate,
not a per-cell tolerance gate.

**Pass^5 — reported, not gated.** Pass^5 (all 5 trials succeed) is the most
brittle estimator at 5 trials: a single flipped trial moves an item from 1 to 0,
so its sampling noise at n=5 is large. Optimizing the subset against it would
chase noise. It is reported for transparency but never used as a gate.

**Ranking statistics.**
- **Kendall-τ** — rank-correlation based on concordant vs discordant pairs;
  τ = 1 means identical orderings. With 6 systems there are 15 ordered pairs.
- **Spearman-ρ** — rank-correlation on the rank values; reported alongside τ.
- **Inversion count** — the number of system pairs whose relative order *flips*
  between full and mini. This is the operational gate: **0 inversions** is
  required. It is stricter and more interpretable than τ alone (τ rounds; a
  single flip among 6 systems is unambiguous as a count).

---

## 4. Methodology / pipeline

The pipeline is a pure-Python sequence. The **per-trial long table is the single
source of truth**: every metric is recomputed from it, never read from
pre-aggregated columns.

**Stage 1 — Load.** Download the 6-system reports from HuggingFace
(`jablonkagroup/corral_runs_reports`) and cache them locally. The download/network
call is isolated; the cache-read path is offline and deterministic.

**Stage 2 — Flatten trials.** Expand the nested `Task Results` column —
`{item_id: {trials: [{trial_id, success, score, ...}]}}` — into a long table with
one row per trial:
`(model, agent, system, environment, level, scope, item_id, trial_id, success, score)`.
A single canonical **verbosity** is used for the headline tables (exposed as a
pipeline flag) so that comparisons are apples-to-apples.

**Stage 3 — Item statistics.** For each item compute `d_i`, `r_i`, `v_i`, and the
degenerate flag, aggregating over the 6 systems (see §2). Discrimination is
computed in **Pass@5 metric space** so that it directly measures contribution to
the reported ranking.

**Stage 4 — Selection (Approach A): per-scope, stratified, discrimination-aware.**
For each scope independently:
1. **Budget.** `k = max(min_floor, round(0.25 × n))`. **Small-scope floor:**
   scopes with `n ≤ 4` are kept *whole* (afm levels, samplemath, catalyst, ml,
   corral_md) — at these sizes there is nothing safe to drop, and 25% would
   leave 0–1 items.
2. **Difficulty stratification.** Items are sorted by `d_i` and split into
   **terciles** (3 difficulty bands) using rank-based banding (robust to ties and
   sparse difficulty values, unlike quantile cuts).
3. **Proportional quotas.** Each band receives a quota proportional to its size,
   the quotas summing to `k`. This keeps the kept set's difficulty spread aligned
   with the scope's, which is the mechanism that **matches the kept Pass@5 mean to
   the scope's full Pass@5 mean** (score protection).
4. **Discrimination-aware ranking within bands.** Inside each band, items are
   ranked by a score that *prefers high discrimination, penalizes trial variance,
   and pushes degenerate items to the bottom*: roughly
   `score = r_i − v_i − 10·[degenerate]`. The top-quota items per band are kept.
   This favors the items that most preserve the **ranking** (ranking protection)
   while the stratification preserves the **score distribution**.
5. **Determinism.** Ties are broken with a tiny deterministic jitter from a seeded
   RNG. The per-scope RNG seed is `seed + stable_hash(scope)`, where `stable_hash`
   is derived from **SHA-256** of the scope name (not Python's built-in `hash`,
   which is salted per process). This makes selection **reproducible across
   processes and machines** for a given seed (default `20260611`).

**Optional fallback (Approach C, off by default).** If validation finds any scope
failing the ±0.05 / inversion gate, a greedy forward-selection pass can be run on
*only* the failing scopes, minimizing the fidelity error directly. It is disabled
by default and logged when triggered, because greedy fitting to the current 6
systems is the most overfit-prone option (see §6, §7).

**Stage 5 — Validate.** Recompute Pass@5, average score, and Pass^5 per system on
the mini set; compute Kendall-τ, Spearman-ρ, and the inversion count (overall /
per-env / per-scope); compute the per-cell delta table and assert ≤ ±0.05 on
Pass@5. Repeat across multiple seeds to report stability of deltas and τ.

**Stage 6 — Manifest and figures.** Emit `corral_mini_tasks.json` (selected
item_ids per scope, with per-item stats for traceability), a markdown fidelity
report (verdict, deltas, τ, full→mini counts), and paper-ready figures:
(a) mini-vs-full per-cell scatter hugging y=x with τ annotation, (b) per-env
score-delta bars with the ±0.05 band, and (c) the shared heatmap regenerated on
the mini set side-by-side with the full set.

---

## 5. Assumptions

The methodology rests on the following assumptions, made explicit so reviewers
can weigh them:

1. **The existing 6-system results are representative** of the kinds of systems
   the benchmark will be used to compare.
2. **Item difficulty and discrimination estimated from these 6 systems
   generalize** to future systems — i.e. an item that separated systems here will
   tend to separate systems later.
3. **Per-trial independence** within an item×system: the 5 trials are treated as
   independent samples for variance estimation.
4. **One canonical verbosity** is the appropriate basis for the headline tables;
   other verbosities are out of scope for the primary selection.
5. **Ranking preservation on the current systems is a reasonable proxy** —
   explicitly *not a guarantee* — for ranking preservation on future systems.
6. **Re-aggregation only:** no model is re-run. corral-mini re-aggregates
   existing trial outcomes; it does not generate new ones.

---

## 6. Design decisions and rationale

| Decision | Rationale |
|---|---|
| **~25% target** | Roughly 4× cost reduction while leaving enough items per scope to keep cell-mean sampling noise below the ±0.05 tolerance. |
| **Question-level granularity; keep all scopes** | Preserves full coverage of the task taxonomy; the leaderboard reports per-scope, so dropping a whole scope would change what is measured. |
| **Empirical difficulty/discrimination over full Bayesian IRT** | With only 6 systems an IRT latent-ability model is under-determined; empirical estimators are stable and tie directly to the Pass@5 space we must protect. IRT kept as an optional future upgrade. |
| **Pass@5 as primary, hard gate** | Pass@5 is the headline leaderboard metric; faithfulness must hold there first. |
| **Per-trial difficulty (3/5 → 0.6) rather than binarized** | Uses all ~30 outcomes per item, giving a finer, lower-variance difficulty estimate and better stratification than collapsing to a single 0/1 per system. |
| **Discrimination in Pass@5 metric space** | Measures each item's contribution to the *reported ranking* directly, rather than to a latent trait. |
| **Down-weight trial variance; drop degenerate items first** | Noisy items destabilize cell means; degenerate items carry ~zero ranking information — both are the safest to shed. |
| **Difficulty stratification + proportional quotas** | Keeps the kept set's score distribution aligned with the scope's, which is what holds the per-cell mean within tolerance. |
| **Small-scope floor (`n ≤ 4` kept whole)** | At these sizes 25% rounds to 0–1 items and any drop badly distorts the cell; there is no safe subsample. |
| **Approach A over pure-random (B)** | Random sampling preserves the *expected* mean but has higher variance and no ranking protection; A targets discriminative, low-noise items deliberately. |
| **Approach A over greedy (C) as default** | Greedy direct-fit to the 6 systems is the most overfit-prone; it is reserved as an opt-in, logged fallback for scopes that fail the gate. |
| **Deterministic SHA-256 seeding** | Reproducibility across processes/machines; Python's built-in `hash` is per-process salted and would break cross-run determinism. |
| **Commit `uv.lock`** | Pins the dependency graph so the manifest is exactly regenerable. |

---

## 7. Limitations and threats to validity

- **Overfitting to the current 3 models.** Selection uses difficulty and
  discrimination derived from 6 systems. If those 6 are unrepresentative, items
  that look discriminative here may be uninformative for a future system class.
  Mitigations: Approach A uses *distributional* signals (stratified difficulty)
  rather than greedy direct fit, and Approach C (the most overfit-prone path) is
  off by default.
- **Pass@5 saturation.** When systems solve most items at least once, Pass@5
  margins compress and the ranking becomes fragile to dropped items. The
  average-score secondary gate is the guard, but saturation remains a structural
  risk in easy scopes.
- **Few systems for discrimination estimates.** A correlation across 6 points is
  itself noisy; `r_i` can be unstable, especially in small scopes. This is the
  central reason full IRT was rejected and why discrimination is *combined* with
  stratification and variance penalties rather than used alone.
- **6-system ranking as a proxy for future systems.** The fidelity gate certifies
  that *these* 6 are preserved; it cannot certify a system not yet run. The mini
  benchmark is a faithful *re-aggregation* of known results, and a *plausible but
  unproven* predictor for new ones.
- **What would invalidate corral-mini.** A new system whose mini-set ranking
  disagrees with its full-set ranking; a future scope whose item difficulty
  distribution differs markedly from the calibration set; or evidence that the
  preserved cells were preserved only because of saturation-driven near-ties. The
  remedy in all cases is recalibration: recompute item stats including the new
  systems and re-select.

---

## 8. Glossary

- **Environment** — top-level CORRAL task family (9 total).
- **Scope / level** — sub-partition of an environment; selection unit.
- **Task / item (`item_id`)** — a single question.
- **Trial** — one of 5 executions of a task by a system (`success`, `score`).
- **System** — a `model | agent` pair; one of the 6 ranked units.
- **Cell** — a `(scope, system)` pair; the unit of the score-tolerance gate.
- **Pass@5** — 1 if any of 5 trials succeeds; primary metric, hard gate.
- **Average score** — mean of the 5 trial scores; secondary ranking gate.
- **Pass^5** — all 5 trials succeed; reported only, never gated.
- **Difficulty `d_i`** — mean per-trial success across systems and trials.
- **Discrimination `r_i`** — correlation between an item's per-system Pass@5 and
  systems' overall Pass@5; ranking-information signal.
- **Trial variance `v_i`** — within-system flip-rate across the 5 trials.
- **Degenerate item** — `d_i` near 0 or 1; ~zero ranking information.
- **Kendall-τ** — pairwise rank-correlation; τ = 1 is identical orderings.
- **Spearman-ρ** — rank-value correlation, reported alongside τ.
- **Inversion count** — number of system pairs whose order flips full→mini; gate
  requires 0.
- **Approach A** — stratified, discrimination-aware per-scope selection (default).
- **Approach B** — pure-random selection (baseline, not used).
- **Approach C** — greedy forward-selection fallback (off by default).
- **Small-scope floor** — scopes with `n ≤ 4` items are kept whole.
- **Stable hash** — SHA-256-derived scope seed for cross-process determinism.
