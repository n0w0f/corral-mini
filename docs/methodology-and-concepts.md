# Corral-Mini: Methodology and Concepts

**Status:** methodology document (post-validation). Describes the **final design
after real-data validation** and reports the observed fidelity numbers. An
earlier revision of this document described the pre-validation design (Approach A
selection, a flat 25%-per-scope budget, and a flat ±0.05 per-pair gate); running the
pipeline on the real dataset forced three substantive changes, recorded in §6.

**Audience:** researchers and reviewers who need to understand, evaluate, and
defend the corral-mini subsampling approach.

---

## 1. Problem statement

CORRAL is a multi-environment agentic benchmark: several environments, several
with multiple levels (scopes), each scope holding many tasks (questions). Every
task is executed **5 times** and scored with **Pass@5**. Running the full
benchmark for a single system is expensive; running it for many candidate
systems during development is prohibitive.

The goal of corral-mini is to select a **~25%** subset of CORRAL's tasks that is
**faithful**: a system's standing computed on the mini set should match its
standing on the full set. Concretely, "faithful" is operationalized against the
existing results of **6 systems** (3 models × 2 agent types: ReAct and
tool-calling) drawn from `jablonkagroup/corral_runs_reports`. The subset is
faithful when, recomputed on the mini set, those 6 systems produce:

1. the **same ranking** (no inversions, overall and per-environment), and
2. **per-environment scores** that match the full-set scores within a
   size-aware tolerance.

There is an inherent tension. Cutting tasks reduces cost but increases
measurement variance and risks distorting the leaderboard: dropping the wrong
items can collapse the gap between two systems, flip a close pair, or shift an
environment's mean past tolerance. The methodology resolves this tension by
**concentrating the cuts where they are statistically harmless** (large
environments, which can lose 80%+ of their items and still measure accurately)
and **protecting small environments** (which are already at their noise floor),
while sampling within each large environment in a way that preserves its
difficulty distribution.

A key honesty constraint: preserving the leaderboard for the **current** 6
systems is a *proxy* for preserving it for *future* systems. We cannot directly
optimize against systems we have not run. The default selection therefore
deliberately avoids fitting to the current six — it is difficulty-stratified
*random* (see §4–§7).

---

## 2. Key concepts and definitions

- **Environment** — a top-level CORRAL task family (e.g. `spectra`, `wetlab`,
  `retro`, `afm`). The score gate and the budget allocation both operate at this
  level.
- **Scope / level** — a sub-partition of an environment (e.g. `spectra-L1`,
  `wetlab-L3`). Selection runs *per scope* within each large environment; the
  full task taxonomy is preserved because every scope is retained.
- **Task / item** — a single question, identified by `item_id` (the task id key
  from the nested results). "Item" is used in the psychometric sense below.
- **Trial** — one of the 5 executions of a task by a given system, with a
  boolean `success` and a continuous `score ∈ [0,1]`.
- **System** — a `model | agent` pair (e.g. `claude-4.5 | react`). The 6 systems
  are the units that get ranked on the leaderboard.
- **Scope×system pair** — one scope evaluated on one system (e.g.
  `spectra-L1 × claude-4.5|react`); one entry in the score table / one heatmap
  square (previously called a "cell"). Its metric is the mean over that scope's
  items of the item-level metric. These are reported as a **diagnostic only**,
  not gated (see §3).
- **Protected environment** — an environment whose total item count is
  ≤ `protect_max` (default 30). Protected environments are **kept whole**; no
  items are dropped from them.
- **Difficulty `d_i`** — for item *i*, the mean per-trial success across all
  systems and all trials. Fine-grained: an item passed on 3 of 5 trials by one
  system contributes 0.6 (not 0/1). With 6 systems × 5 trials this averages ~30
  outcomes per item. Difficulty drives the **stratification** used by the
  default (random) selector.
- **Discrimination `r_i`** — the correlation between an item's per-system Pass@5
  and each system's overall Pass@5. High `r_i` means the item *separates* strong
  from weak systems. Discrimination is computed for every item but is **only
  used by the optional Approach A**, not by the default selector (see §6 for why
  preferring high-discrimination items biases per-system scores).
- **Trial variance `v_i`** — the within-system flip-rate across the 5 trials,
  averaged over systems. High `v_i` flags noisy items; used only by Approach A.
- **Degenerate item** — an item with `d_i` near 0 or near 1 (outside
  `(0.05, 0.95)`). Everyone fails it or everyone passes it; it carries ~zero
  ranking information.
- **Size-aware tolerance** — the per-environment score tolerance,
  `tol_env = max(0.05, 2·sqrt(0.25 / n_kept_env))`, which scales the allowed
  delta to the binomial sampling noise of the kept sample (see §3).
- **`tie_eps`** — the near-tie exemption (default 0.02) used in the inversion
  count: two systems whose full-benchmark scores differ by less than `tie_eps`
  are treated as statistically tied, so an order-flip between them is not counted
  as an inversion (see §3).

**Connection to measurement theory.** Difficulty and discrimination are the two
classical item parameters of **Classical Test Theory (CTT)** and **Item Response
Theory (IRT)**. In IRT, an item's discrimination is the slope of its
characteristic curve and its difficulty is the ability level at which a 50%
success probability is reached. The repository contains IRT infrastructure, but
corral-mini deliberately uses a **lighter, empirical** estimator instead of a
full Bayesian IRT fit. The reason is the **number of systems**: with only 6
"respondents," a latent-ability IRT model is badly under-determined — its
posteriors would be wide and the fitted item parameters fragile. Empirical
difficulty (a mean) is stable, interpretable, and is exactly the quantity the
default selector stratifies on. Full IRT remains an optional later upgrade.

---

## 3. Metrics and the fidelity criterion

Three metrics are computed; they play different roles.

| Metric | Role | Definition |
|---|---|---|
| **Pass@5** | primary, **hard gate** | per item×system: `1.0` if any of the 5 trials succeeded, else `0.0`; per env: item-weighted mean over the env's items |
| **Average score** | secondary ranking gate | per item×system: mean of the 5 trial `score`s; per env: item-weighted mean |
| **Pass^5** | report only | fraction of items where *all* 5 trials succeed |

Scores are aggregated **item-weighted within an environment**, and the overall
score per system is the mean over environments (so a 440-item env and a 15-item
env each contribute on their own terms, and the gate is checked at the env
level).

**Pass@5 — the hard gate.** The mini set must, on Pass@5:
- preserve the ranking of all 6 systems with **0 inversions** (Kendall tau ≈ 1),
  checked at **two levels — overall and per-environment**; and
- keep every **per-environment mean within the size-aware tolerance**
  `tol_env = max(0.05, 2·sqrt(0.25 / n_kept_env))`.

**Why the flat ±0.05 per-pair gate was abandoned.** The original design gated each
scope×system pair to ±0.05 on Pass@5. This is **statistically impossible at
25%**. Pass@5 is binary per item (0 or 1), so a per-pair mean over `n` kept items is
a binomial proportion whose standard error at `p = 0.5` is `sqrt(0.25/n)`. With
n ≈ 14 kept items — typical for a subsampled scope — that SE is ≈ 0.13, almost
three times the ±0.05 tolerance. The per-pair mean would breach ±0.05 from sampling
noise alone, *regardless of which items were chosen or which method was used*.
No selection algorithm can defeat the central limit theorem. Per scope×system
per-pair deltas are therefore still computed, but **reported as diagnostics only,
never gated.**

**Why the gate moved to the environment level with a size-aware tolerance.**
Aggregating to the environment pools many more items (e.g. spectra keeps ~55
items, wetlab ~30), shrinking the binomial SE. The tolerance is then scaled to
that SE: `tol_env = max(0.05, 2·sqrt(0.25 / n_kept_env))`, with a 0.05 floor so
that very large kept samples are not held to an unrealistically tight band.

**Why 2-sigma, not 1-sigma.** A ±1·SE band around the true value is exceeded by
sampling noise roughly **32%** of the time (it is a 68% coverage interval), so
requiring *zero* env×system pairs to exceed a 1·SE band would be asking for something
that pure noise cannot reliably deliver — a faithful subset would fail the gate
about a third of the time by chance. A ±2·SE band is the conventional ~95%
interval; exceedances are then genuinely informative rather than expected noise.

**Average score — secondary ranking gate.** Pass@5 can *saturate*: when a system
solves most items at least once, its Pass@5 approaches 1.0 and compresses, so the
margin between strong systems shrinks toward zero and becomes fragile — a single
dropped item can flip a near-tie. Average score does not saturate the same way
(it integrates partial and multi-trial information), so requiring the
average-score ranking to *also* be preserved guards against selections that pass
the Pass@5 ranking only because the margins are razor-thin. Average score is a
ranking gate, not a per-env tolerance gate.

**Pass^5 — reported, not gated.** Pass^5 (all 5 trials succeed) is the most
brittle estimator at 5 trials: a single flipped trial moves an item from 1 to 0,
so its sampling noise at n=5 is large. Optimizing the subset against it would
chase noise. It is reported for transparency but never used as a gate.

**Ranking statistics.**
- **Kendall tau** — rank-correlation based on concordant vs discordant pairs;
  tau = 1 means identical orderings. We use scipy's `kendalltau`, which computes
  **tau-b**, the variant that explicitly handles exact ties. With 6 systems there
  are 15 ordered pairs.
- **Spearman rho** — rank-correlation on the rank values; reported alongside tau.
- **Inversion count with `tie_eps` exemption** — the operational gate is **0
  inversions**: the number of system pairs whose relative order *flips* between
  full and mini. tau-b only treats values that are **exactly equal** as tied, but
  our leaderboard contains pairs that are *distinct yet closer than measurement
  noise*. For example `gpt-4o | tool_calling` (0.495) and `gpt-oss | react`
  (0.488) differ by only 0.007 — a difference far below the sampling noise of a
  25% subsample. tau-b would treat their flip as a genuine discordance, but it is
  not meaningfully a ranking error. The `tie_eps = 0.02` exemption captures this:
  two systems whose *full-benchmark* scores differ by less than `tie_eps` are
  treated as a statistical tie, and their order-flip on the mini set is not
  counted as an inversion. `tie_eps` is therefore needed *in addition to* tau-b,
  not instead of it.

---

## 4. Methodology / pipeline

The pipeline is a pure-Python sequence. The **per-trial long table is the single
source of truth**: every metric is recomputed from it, never read from
pre-aggregated columns.

**Stage 1 — Load.** Download the 6-system reports from HuggingFace
(`jablonkagroup/corral_runs_reports`) and cache them locally. The dataset stores
**one parquet per `model-environment` config (24 files)**. We read each parquet
**directly with pandas** rather than via `datasets.load_dataset`, because the
shards have inconsistent Arrow schemas — a column typed `int64` in one shard is
all-`null` in another — which makes `load_dataset`'s cross-shard schema
unification fail. Reading each parquet independently and concatenating in pandas
sidesteps the unification entirely.

**Stage 2 — Flatten trials.** Expand the nested `Task Results` column —
`{item_id: {trials: [{trial_id, success, score, ...}]}}` — into a long table with
one row per trial:
`(model, agent, system, verbosity, environment, level, scope, item_id, trial_id, success, score)`.

**Verbosity.** The data ships **three tool-verbosity conditions —
`brief` / `workflow` / `comprehensive`** — and each is a *full* 6-system × 8-env
set. These are distinct experimental conditions; **pooling them would mix
conditions** and is not done. The canonical headline verbosity is **`workflow`**
(the pipeline default); the other two are selectable via a flag. All headline
numbers in §4.x and §6 are for `workflow`.

**Stage 3 — Item statistics.** For each item compute `d_i`, `r_i`, `v_i`, and the
degenerate flag, aggregating over the 6 systems (see §2). Discrimination is
computed in **Pass@5 metric space**. Note that only `d_i` feeds the default
selector; `r_i` and `v_i` are consumed only by the optional Approach A.

**Stage 4 — Budget allocation (benchmark-level 25%).** The budget is fixed at the
**benchmark level**, not flat per scope:
1. Compute the total scope×item pairs `N` and the budget `B = round(0.25 × N)`.
2. **Protect small environments.** Every environment whose total item count is
   ≤ `protect_max` (default 30) is **kept whole**. Its items still count against
   `B`. Rationale: a tiny environment is already at its statistical noise floor;
   cutting it turns its score into pure noise, and there is nothing safe to drop.
3. **Absorb the cut in the large environments — floor-first.** A naive uniform
   fraction would cut a large environment *below* the protection level (the old
   rule cut retro 124→17, smaller than a protected env — incoherent). Instead:
   - Each large environment is first granted a **floor** of
     `min(size, min_env_keep)` items, where `min_env_keep` defaults to
     `protect_max` (30). This guarantees **no kept environment is smaller than a
     protected one**.
   - The **leftover** budget `R − Σ floors` is then distributed proportionally
     to environment size (capped at each env's size).
   - **Fallback:** if the floors alone exceed the available budget (aggressive
     `frac`), the budget is split proportionally instead — an equalized, lowered
     floor — so no environment starves.
   On the real data: retro→33, wetlab→35, spectra→40, landing at exactly 25%.
   Because the floor dominates here, the three large envs end up close in size;
   the proportional term only breaks the remaining ties.

4. **Split each env target across its scopes** proportionally to scope size
   (largest-remainder rounding), so the floor is an *environment*-level guarantee
   rather than per-scope — an env's small scopes may still be cut hard as long as
   the environment total clears the floor.

**Stage 5 — Selection within each subsampled scope.** For each scope in a large
environment, with its allocated per-scope keep-count `k`:

- *Default — Approach B (difficulty-stratified random).*
  1. Sort items by `d_i` and split into **terciles** using rank-based banding
     (robust to ties and sparse difficulty values, unlike quantile cuts).
  2. Allocate `k` proportionally across the three bands, summing exactly to `k`.
     This keeps the kept set's difficulty spread aligned with the scope's, which
     matches the kept Pass@5 mean to the scope's mean.
  3. Within each band, pick items **uniformly at random** (seeded). Because the
     choice within a band is unbiased, the per-system scores are unbiased — no
     system is systematically helped or hurt.
  4. *Determinism.* The per-scope RNG seed is `seed + stable_hash(scope)`, where
     `stable_hash` is derived from **SHA-256** of the scope name (not Python's
     built-in `hash`, which is salted per process). Selection is therefore
     reproducible across processes and machines for a given seed (default
     `20260611`).

- *Optional — Approach A (discrimination-aware).* Same stratification, but within
  each band items are ranked by `r_i − v_i − 10·[degenerate]` (prefer high
  discrimination, penalize trial variance, push degenerate items to the bottom)
  and the top-`k` are kept. This is **off by default** (`method="discrimination"`
  to enable). It preserves ranking strongly but **inflates score spread** (see
  §6) and is more model-dependent; use only when corral-mini is treated purely as
  a ranking instrument.

- *Optional — Approach C (greedy fallback).* If an environment fails the gate, a
  greedy forward-selection pass can directly minimize per-env fidelity error on
  the failing environment. Off by default, logged when triggered; the most
  overfit-prone path.

**Stage 6 — Validate.** Recompute Pass@5, average score, and Pass^5 per system on
the mini set (item-weighted within env); compute Kendall tau, Spearman rho, the
inversion count with `tie_eps` (overall and per-env), and the per-env score
deltas against the size-aware tolerance. Compute the per scope×system pair delta
table as a **diagnostic**. Repeat across multiple seeds to report the stability
of deltas, tau, and the gate verdict.

**Stage 7 — Manifest and figures.** Emit `corral_mini_tasks.json` (selected
item_ids per scope, with per-item stats for traceability), a markdown fidelity
report (verdict, deltas, tau, full→mini counts), and paper-ready figures:
(a) mini-vs-full per-pair scatter hugging y=x with a tau annotation, (b) per-env
score-delta bars with the tolerance band, and (c) the shared heatmap regenerated
on the mini set side-by-side with the full set.

### 4.1 Real-data validation results

The pipeline **has been run** on the real dataset (`workflow` verbosity, default
seed `20260611`, Approach B, `frac=0.25`, `protect_max=30`). Observed outcome:

- **Coverage.** Kept **225 / 901** scope×item pairs (**25.0%**).
- **Budget allocation (floor-first).** Protected environments kept whole: `afm`
  (29 items), `catalyst` (24), `md` (19), `ml` (15), `resistor` (30) — 117 items
  across 5 environments. Large environments hit the floor first, then share the
  leftover by size: `retro` → **33**, `wetlab` → **35**, `spectra` → **40**.
  Every kept environment therefore has ≥ 30 items.
- **Pass@5 fidelity.** Kendall tau = **1.000**, Spearman = **1.000**,
  **0 ranking inversions**, max |env delta| = **0.096**, mean |env delta| =
  **0.015**, env×system pairs over tolerance = **0 / 48**.
- **Average-score fidelity.** tau = **1.000**, **0 inversions**,
  mean |env delta| = **0.012**.
- **Seed robustness.** The full gate **passes on 8 of 10 tested seeds** (the
  floor-first rule gives retro a larger, less noisy sample than the old uniform
  fraction, which improved robustness from 7/10). The 2 failures are marginal:
  the genuine `gpt-4o | tool_calling` / `gpt-oss | react` near-tie (0.495 vs
  0.488) flips. We report this honestly: it is **not** 10/10, and the failures
  cluster on a statistical near-tie at the edge of what any 25% subsample can
  resolve.

---

## 5. Assumptions

The methodology rests on the following assumptions, made explicit so reviewers
can weigh them:

1. **The existing 6-system results are representative** of the kinds of systems
   the benchmark will be used to compare.
2. **Item difficulty estimated from these 6 systems generalizes** to future
   systems — i.e. the difficulty distribution that the default selector
   stratifies on is reasonably stable across system classes. (The default no
   longer relies on discrimination generalizing, since it does not use
   discrimination.)
3. **Per-trial independence** within an item×system: the 5 trials are treated as
   independent samples for variance estimation and for the binomial SE used in
   the size-aware tolerance.
4. **One canonical verbosity** (`workflow`) is the appropriate basis for the
   headline tables; the other two verbosities are full alternative conditions,
   not to be pooled.
5. **Ranking preservation on the current systems is a reasonable proxy** —
   explicitly *not a guarantee* — for ranking preservation on future systems.
6. **Re-aggregation only:** no model is re-run. corral-mini re-aggregates
   existing trial outcomes; it does not generate new ones.
7. **Small environments are at their noise floor.** Protecting them whole is
   premised on the view that any cut to them produces noise rather than signal,
   so they contribute their full information to the mini benchmark.

---

## 6. Design decisions and rationale

The first three rows record the **real-data pivots** away from the original
design; the remainder are decisions carried forward.

| Decision | Rationale |
|---|---|
| **Default selection: Approach B (difficulty-stratified random), not Approach A** | On the real data, Approach A's preference for high-discrimination items systematically **inflated score spread** — strong systems pushed up by as much as +0.12 and weak systems down by −0.19 in overall Pass@5 — even though it preserved ranking (tau = 1.0). Random selection within difficulty bands is **unbiased for per-system scores** and gave roughly half the per-env score error. Approach A is retained as an optional, more model-dependent, ranking-only mode. |
| **Environment-level, size-aware 2-sigma gate, not flat per-pair ±0.05** | A flat per-pair ±0.05 gate is **statistically impossible at 25%**: binary Pass@5 over n ≈ 14 kept items has binomial SE ≈ 0.13, so the per-pair mean breaches ±0.05 on noise alone regardless of method. The gate moved to the env level, where pooling shrinks the SE, with `tol_env = max(0.05, 2·sqrt(0.25/n_kept_env))`. 2-sigma (not 1-sigma) because a 1·SE band is exceeded ~32% of the time by chance. Per-pair deltas remain a diagnostic. |
| **Tiered env budget (benchmark-level 25%), not flat 25% per scope** | Cutting tiny environments turns their scores into pure noise; cutting large ones is nearly free. Fixing the budget at the benchmark level, protecting environments ≤ `protect_max` (30) whole, and absorbing the cut in the large environments concentrates the loss where it is statistically harmless and protects the fragile small environments — landing at exactly 25% overall. |
| **Floor-first allocation across large envs, not a uniform fraction** | A uniform `frac_large` (≈ 0.138) cut retro from 124 to 17 items — *below* the `protect_max` threshold we deemed too small to subsample, which is self-contradictory. The floor-first rule grants every kept env `min_env_keep` (= `protect_max` = 30) items first, then spreads leftover by size, so **no kept env is smaller than a protected one**. On real data retro→33/wetlab→35/spectra→40, and seed robustness rose from 7/10 to 8/10 because retro's larger sample is less noisy. A proportional fallback handles budgets too small to fund all floors. |
| **~25% target** | Roughly 4× cost reduction while leaving enough items at the *environment* level to keep env-mean sampling noise inside the size-aware tolerance. |
| **Question-level granularity; keep all scopes** | Preserves full coverage of the task taxonomy; the leaderboard reports per-scope, so dropping a whole scope would change what is measured. |
| **Empirical difficulty over full Bayesian IRT** | With only 6 systems an IRT latent-ability model is under-determined; empirical difficulty is stable and is exactly the quantity the stratifier needs. IRT kept as an optional future upgrade. |
| **Pass@5 as primary, hard gate** | Pass@5 is the headline leaderboard metric; faithfulness must hold there first. |
| **Per-trial difficulty (3/5 → 0.6) rather than binarized** | Uses all ~30 outcomes per item, giving a finer, lower-variance difficulty estimate and better stratification than collapsing to a single 0/1 per system. |
| **`tie_eps = 0.02` near-tie exemption on top of tau-b** | tau-b only treats *exactly* equal scores as tied, but the leaderboard has distinct pairs closer than measurement noise (e.g. 0.495 vs 0.488). `tie_eps` exempts such full-set near-ties from the inversion count so a noise-driven flip of a statistical tie is not scored as a ranking error. |
| **Canonical verbosity = `workflow`; do not pool** | The three verbosity conditions are separate experiments; pooling mixes conditions. `workflow` is the headline; others available via flag. |
| **Deterministic SHA-256 seeding** | Reproducibility across processes/machines; Python's built-in `hash` is per-process salted and would break cross-run determinism. |
| **Read parquets directly, not `load_dataset`** | The 24 per-config parquet shards have inconsistent Arrow schemas (an `int64` column is all-`null` in some shards); `datasets.load_dataset` fails on schema unification, so we read each parquet with pandas and concatenate. |

---

## 7. Limitations and threats to validity

- **Overfitting to the current 3 models — much reduced.** The default selector
  is difficulty-stratified *random* and does not fit to the 6 systems at all, so
  the strongest form of this threat (greedy fitting) is no longer on the default
  path. A residual dependence remains: the *difficulty* stratification and the
  *protection budget* are calibrated from these systems. If a future system class
  finds a currently-easy environment hard, the difficulty bands could be
  mis-aligned. The optional Approach A and C reintroduce stronger model
  dependence and are off by default for this reason.
- **Pass@5 saturation.** When systems solve most items at least once, Pass@5
  margins compress and the ranking becomes fragile to dropped items. The
  average-score secondary gate is the guard, but saturation remains a structural
  risk in easy environments — and is the mechanism behind the
  `gpt-4o` / `gpt-oss` near-tie that drives the seed-to-seed gate failures.
- **Small-environment noise floor.** Protected environments are kept whole
  precisely because they cannot be subsampled without their scores collapsing to
  noise. This is a hard limit, not a design choice we can tune away: the cost
  savings of corral-mini come entirely from the large environments. If a future
  CORRAL version has many small environments, the achievable cut shrinks.
- **6-system ranking as a proxy for future systems.** The fidelity gate certifies
  that *these* 6 are preserved; it cannot certify a system not yet run. The mini
  benchmark is a faithful *re-aggregation* of known results and a *plausible but
  unproven* predictor for new ones.
- **The gate passes on a majority, not all, seeds.** On the real data the full
  gate passes on 8 of 10 tested seeds; the 2 failures are marginal — the genuine
  `gpt-4o`/`gpt-oss` near-tie flipping. This is an honest statement of the
  residual risk at 25%: a faithful subsample is not *guaranteed* on every seed,
  and the near-tie between two systems is at the edge of what any 25% sample can
  resolve.
- **What would invalidate corral-mini.** A new system whose mini-set ranking
  disagrees with its full-set ranking by more than a `tie_eps` margin; a future
  environment whose item difficulty distribution differs markedly from the
  calibration set; or evidence that preserved environments were preserved only
  because of saturation-driven near-ties. The remedy in all cases is
  recalibration: recompute item stats including the new systems and re-select.

---

## 8. Glossary

- **Environment** — top-level CORRAL task family; the level the budget and the
  score gate operate on.
- **Scope / level** — sub-partition of an environment; selection unit within a
  large environment.
- **Task / item (`item_id`)** — a single question.
- **Trial** — one of 5 executions of a task by a system (`success`, `score`).
- **System** — a `model | agent` pair; one of the 6 ranked units.
- **Protected environment** — total items ≤ `protect_max` (default 30); kept
  whole.
- **Budget allocation** — benchmark-level 25%: protect small envs whole, then
  **floor-first** for large envs (each granted `min_env_keep` items before the
  leftover is shared by size), so no kept env is smaller than a protected one.
- **`min_env_keep`** — per-environment floor for kept large envs (default
  `protect_max` = 30); scaled down only if floors exceed the budget.
- **Pass@5** — 1 if any of 5 trials succeeds; primary metric, hard gate.
- **Average score** — mean of the 5 trial scores; secondary ranking gate.
- **Pass^5** — all 5 trials succeed; reported only, never gated.
- **Difficulty `d_i`** — mean per-trial success across systems and trials; drives
  stratification.
- **Discrimination `r_i`** — correlation between an item's per-system Pass@5 and
  systems' overall Pass@5; used only by the optional Approach A.
- **Trial variance `v_i`** — within-system flip-rate across the 5 trials; used
  only by Approach A.
- **Degenerate item** — `d_i` near 0 or 1; ~zero ranking information.
- **Size-aware tolerance** — `tol_env = max(0.05, 2·sqrt(0.25/n_kept_env))`; the
  per-env score gate, scaled to the kept-sample binomial noise (2-sigma band).
- **`tie_eps`** — near-tie exemption (default 0.02): full-set score differences
  below this are treated as ties and exempt from the inversion count.
- **Kendall tau (tau-b)** — pairwise rank-correlation handling exact ties;
  tau = 1 is identical orderings.
- **Spearman rho** — rank-value correlation, reported alongside tau.
- **Inversion count** — number of system pairs whose order flips full→mini, with
  the `tie_eps` exemption; gate requires 0.
- **Approach B** — difficulty-stratified *random* selection (default; unbiased
  for per-system scores).
- **Approach A** — difficulty-stratified, discrimination-aware selection
  (optional; ranking-focused, inflates score spread).
- **Approach C** — greedy forward-selection fallback (optional, off by default).
- **Stable hash** — SHA-256-derived scope seed for cross-process determinism.
