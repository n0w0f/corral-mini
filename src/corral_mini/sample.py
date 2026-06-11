"""Per-environment-budgeted, difficulty-stratified item selection (spec §6).

Default selection is Approach B (difficulty-stratified *random*), which is
unbiased for per-system scores. Approach A (discrimination-aware) is available
via ``method="discrimination"`` but inflates score spread — see spec §0.

Budget is allocated at the benchmark level: small environments (total items
<= ``protect_max``) are kept whole, and the remaining 25% budget is absorbed by
the large environments at a uniform fraction.
"""
import hashlib

import numpy as np
import pandas as pd
from loguru import logger

_N_BANDS = 3  # difficulty terciles


def _stable_hash(s: str) -> int:
    """Stable hash for deterministic seeding across processes (not Python's hash())."""
    return int(hashlib.sha256(s.encode()).hexdigest(), 16) % 100000


def _env_of(scope: str) -> str:
    """Environment name from a scope label like 'spectra-L1' -> 'spectra'."""
    return scope.rsplit("-L", 1)[0]


def _band_quotas(n: int, k: int, band_sizes: dict[int, int]) -> dict[int, int]:
    """Proportional per-band quota summing exactly to k."""
    quotas: dict[int, int] = {}
    remaining = k
    bands_sorted = sorted(band_sizes)
    for i, b in enumerate(bands_sorted):
        if i == len(bands_sorted) - 1:
            quotas[b] = remaining
        else:
            q = int(round(k * band_sizes[b] / n))
            q = min(q, band_sizes[b], remaining)
            quotas[b] = q
            remaining -= q
    return quotas


def _select_one_scope(
    stats: pd.DataFrame, k: int, rng: np.random.Generator, method: str
) -> pd.DataFrame:
    """Pick k items from one scope.

    method:
      - "random": difficulty-stratified random (Approach B, default)
      - "discrimination": difficulty-stratified, discrimination-ranked (Approach A)
      - "uniform": naive uniform random, NO difficulty stratification (baseline)
    """
    if k >= len(stats):
        return stats
    if method == "uniform":
        idx = rng.choice(stats.index.values, size=k, replace=False)
        return stats.loc[idx].reset_index(drop=True)
    df = stats.copy()
    order = df["difficulty"].rank(method="first")
    df["band"] = np.floor((order - 1) / len(df) * _N_BANDS).astype(int).clip(0, _N_BANDS - 1)

    quotas = _band_quotas(len(df), k, df["band"].value_counts().to_dict())

    picks = []
    for b in sorted(quotas):
        sub = df[df["band"] == b]
        q = min(quotas.get(b, 0), len(sub))
        if q <= 0:
            continue
        if method == "discrimination":
            # prefer high discrimination, penalize noise; non-degenerate first
            rank_score = (
                sub["discrimination"].fillna(0.0)
                - sub["trial_variance"].fillna(0.0)
                - sub["degenerate"].astype(float) * 10.0
            )
            jitter = rng.random(len(sub)) * 1e-6
            chosen = (
                sub.assign(_s=rank_score.values + jitter)
                .sort_values("_s", ascending=False)
                .head(q)
                .drop(columns="_s")
            )
        else:  # "random" (Approach B, default)
            idx = rng.choice(sub.index.values, size=q, replace=False)
            chosen = sub.loc[idx]
        picks.append(chosen.drop(columns="band"))
    return pd.concat(picks, ignore_index=True)


def allocate_budget(
    stats: pd.DataFrame,
    frac: float,
    protect_max: int,
    min_env_keep: int | None = None,
) -> tuple[set[str], dict[str, int]]:
    """Allocate the benchmark-level budget across environments.

    Rules:
      1. Environments with total items <= ``protect_max`` are **protected** (kept
         whole). Their items count against the budget.
      2. Each large environment is first granted a **floor** of
         ``min(env_size, min_env_keep)`` items — so no kept environment ends up
         smaller than ``min_env_keep`` (which defaults to ``protect_max``, making
         every kept env at least as large as a protected one).
      3. Any **leftover** budget after floors is distributed proportionally to
         environment size.
      4. **Fallback:** if the floors alone exceed the remaining budget, the
         remaining budget is split proportionally instead (an equalized,
         lowered floor) so the benchmark-level total is respected and no env
         starves.

    Returns ``(protected_envs, targets)`` where ``targets`` maps each large
    environment to its target kept-item count. Protected envs are not in
    ``targets`` (they are kept whole).
    """
    if min_env_keep is None:
        min_env_keep = protect_max

    env_sizes = stats.assign(_env=stats["scope"].map(_env_of)).groupby("_env").size()
    total = int(env_sizes.sum())
    budget = round(frac * total)

    protected = set(env_sizes[env_sizes <= protect_max].index)
    protected_count = int(env_sizes[env_sizes <= protect_max].sum())
    large = env_sizes[env_sizes > protect_max]

    if large.empty:
        return protected, {}

    remaining = max(0, budget - protected_count)
    large_total = int(large.sum())

    floors = {env: min(int(n), min_env_keep) for env, n in large.items()}
    floor_sum = sum(floors.values())

    if floor_sum > remaining:
        # Fallback: floors don't fit — split remaining proportionally to size,
        # capped at env size. This yields an equalized, lowered floor.
        targets = {
            env: min(int(n), max(0, round(remaining * int(n) / large_total)))
            for env, n in large.items()
        }
        return protected, targets

    # Floors fit. Distribute leftover proportionally to size, capped at env size.
    leftover = remaining - floor_sum
    targets = {}
    for env, n in large.items():
        extra = round(leftover * int(n) / large_total) if large_total else 0
        targets[env] = min(int(n), floors[env] + extra)
    return protected, targets


def _split_env_target_across_scopes(
    scope_sizes: dict[str, int], env_target: int
) -> dict[str, int]:
    """Split a per-env target keep-count across its scopes, proportional to size.

    Largest-remainder rounding so the per-scope counts sum exactly to env_target.
    """
    env_size = sum(scope_sizes.values())
    if env_size == 0 or env_target >= env_size:
        return dict(scope_sizes)  # keep all
    raw = {s: env_target * n / env_size for s, n in scope_sizes.items()}
    floored = {s: int(np.floor(v)) for s, v in raw.items()}
    deficit = env_target - sum(floored.values())
    # hand out the remaining units to the largest fractional remainders
    remainders = sorted(raw, key=lambda s: raw[s] - floored[s], reverse=True)
    for s in remainders[:deficit]:
        floored[s] = min(scope_sizes[s], floored[s] + 1)
    return floored


def select_global_uniform(
    stats: pd.DataFrame, frac: float = 0.25, seed: int = 20260611
) -> pd.DataFrame:
    """Naive baseline: uniformly sample ``frac`` of ALL items across the whole
    benchmark, ignoring environment structure, protection, and stratification.

    This is the strawman to beat — it lets tiny environments be cut to near-zero
    and makes no attempt to balance difficulty. Used only for comparison plots,
    never as the production selector.
    """
    k = round(frac * len(stats))
    rng = np.random.default_rng(seed)
    idx = rng.choice(stats.index.values, size=k, replace=False)
    sel = stats.loc[idx].reset_index(drop=True)
    kept_envs = sel["scope"].map(_env_of).nunique()
    logger.info(f"global-uniform: kept {len(sel)}/{len(stats)} across {kept_envs} envs "
                f"(no protection, no stratification)")
    return sel


def select_items(
    stats: pd.DataFrame,
    frac: float = 0.25,
    protect_max: int = 30,
    min_env_keep: int | None = None,
    method: str = "random",
    seed: int = 20260611,
) -> pd.DataFrame:
    """Select a subset of items with a benchmark-level budget.

    Args:
        stats: output of compute_item_stats (one row per item, with a ``scope``).
        frac: benchmark-level keep fraction (default 0.25).
        protect_max: environments with total items <= this are kept whole.
        min_env_keep: per-environment floor for kept envs (defaults to
            ``protect_max`` — so every kept env is at least as large as a
            protected one). Scaled down only if floors exceed the budget.
        method: "random" (Approach B, default, unbiased) or "discrimination"
            (Approach A, ranking-focused, inflates score spread).
        seed: base RNG seed; per-scope seeds derive deterministically from it.

    Returns:
        DataFrame of selected item rows (same columns as ``stats``).
    """
    protected, env_targets = allocate_budget(stats, frac, protect_max, min_env_keep)
    logger.info(
        f"Budget: protected envs {sorted(protected)} kept whole; "
        f"large-env targets {env_targets} (method={method})"
    )

    # per-env scope sizes, to split each env target across its scopes
    scope_sizes_by_env: dict[str, dict[str, int]] = {}
    for scope, grp in stats.groupby("scope"):
        scope_sizes_by_env.setdefault(_env_of(scope), {})[scope] = len(grp)

    scope_targets: dict[str, int] = {}
    for env, target in env_targets.items():
        scope_targets.update(
            _split_env_target_across_scopes(scope_sizes_by_env[env], target)
        )

    out = []
    for scope, grp in stats.groupby("scope"):
        env = _env_of(scope)
        n = len(grp)
        if env in protected:
            logger.info(f"{scope}: env '{env}' protected — kept whole ({n})")
            out.append(grp)
            continue
        k = max(1, scope_targets.get(scope, 0))
        scope_rng = np.random.default_rng(seed + _stable_hash(scope))
        sel = _select_one_scope(grp, k, scope_rng, method)
        logger.info(f"{scope}: kept {len(sel)}/{n}")
        out.append(sel)
    return pd.concat(out, ignore_index=True)
