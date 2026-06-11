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
    """Pick k items from one scope: stratify by difficulty terciles, then within
    each band either pick at random (Approach B) or by discrimination (Approach A)."""
    if k >= len(stats):
        return stats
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
    stats: pd.DataFrame, frac: float, protect_max: int
) -> tuple[set[str], float]:
    """Decide which environments are protected and the keep-fraction for the rest.

    Returns ``(protected_envs, frac_large)`` where protected environments are kept
    whole and every large-environment scope is subsampled at ``frac_large`` so the
    benchmark-level total lands at ``frac``.
    """
    env_sizes = stats.assign(_env=stats["scope"].map(_env_of)).groupby("_env").size()
    total = int(env_sizes.sum())
    budget = round(frac * total)

    protected = set(env_sizes[env_sizes <= protect_max].index)
    protected_count = int(env_sizes[env_sizes <= protect_max].sum())
    large_total = int(env_sizes[env_sizes > protect_max].sum())

    if large_total == 0:
        return protected, 0.0
    frac_large = max(0.0, (budget - protected_count) / large_total)
    return protected, frac_large


def select_items(
    stats: pd.DataFrame,
    frac: float = 0.25,
    min_floor: int = 1,
    protect_max: int = 30,
    method: str = "random",
    seed: int = 20260611,
) -> pd.DataFrame:
    """Select a subset of items with a benchmark-level budget.

    Args:
        stats: output of compute_item_stats (one row per item, with a ``scope``).
        frac: benchmark-level keep fraction (default 0.25).
        min_floor: minimum kept items per subsampled scope.
        protect_max: environments with total items <= this are kept whole.
        method: "random" (Approach B, default, unbiased) or "discrimination"
            (Approach A, ranking-focused, inflates score spread).
        seed: base RNG seed; per-scope seeds derive deterministically from it.

    Returns:
        DataFrame of selected item rows (same columns as ``stats``).
    """
    protected, frac_large = allocate_budget(stats, frac, protect_max)
    logger.info(
        f"Budget: protected envs {sorted(protected)} kept whole; "
        f"large envs subsampled at frac={frac_large:.3f} (method={method})"
    )

    out = []
    for scope, grp in stats.groupby("scope"):
        env = _env_of(scope)
        n = len(grp)
        if env in protected:
            logger.info(f"{scope}: env '{env}' protected — kept whole ({n})")
            out.append(grp)
            continue
        k = max(min_floor, round(frac_large * n))
        scope_rng = np.random.default_rng(seed + _stable_hash(scope))
        sel = _select_one_scope(grp, k, scope_rng, method)
        logger.info(f"{scope}: kept {len(sel)}/{n}")
        out.append(sel)
    return pd.concat(out, ignore_index=True)
