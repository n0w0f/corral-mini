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
