"""Approach A: difficulty-stratified, discrimination-aware per-scope selection (spec §6)."""
import hashlib
import numpy as np
import pandas as pd
from loguru import logger

_N_BANDS = 3  # difficulty terciles


def _stable_hash(s: str) -> int:
    """Stable hash function for deterministic seeding across processes."""
    return int(hashlib.sha256(s.encode()).hexdigest(), 16) % 100000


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
        # per-scope rng derived deterministically from seed + stable hash
        scope_rng = np.random.default_rng(seed + _stable_hash(scope))
        sel = _select_one_scope(grp, k, scope_rng)
        logger.info(f"{scope}: kept {len(sel)}/{n}")
        out.append(sel)
    return pd.concat(out, ignore_index=True)
