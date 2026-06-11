import json
import pandas as pd
from corral_mini.manifest import build_manifest, write_manifest

SELECTED = pd.DataFrame({
    "scope": ["spectra-L1", "spectra-L1", "wetlab-L2"],
    "item_id": ["u1", "u2", "u9"],
    "difficulty": [0.4, 0.6, 0.5],
    "discrimination": [0.8, 0.7, 0.9],
    "trial_variance": [0.1, 0.0, 0.2],
    "degenerate": [False, False, False],
})
FULL_COUNTS = {"spectra-L1": 20, "wetlab-L2": 10}


def test_build_manifest_groups_by_scope():
    m = build_manifest(SELECTED, FULL_COUNTS)
    assert m["scopes"]["spectra-L1"]["kept"] == 2
    assert m["scopes"]["spectra-L1"]["total"] == 20
    assert set(m["scopes"]["spectra-L1"]["item_ids"]) == {"u1", "u2"}


def test_build_manifest_has_totals():
    m = build_manifest(SELECTED, FULL_COUNTS)
    assert m["summary"]["total_kept"] == 3
    assert m["summary"]["total_full"] == 30


def test_write_manifest_roundtrips(tmp_path):
    path = tmp_path / "manifest.json"
    m = build_manifest(SELECTED, FULL_COUNTS)
    write_manifest(m, path)
    loaded = json.loads(path.read_text())
    assert loaded["summary"]["total_kept"] == 3
