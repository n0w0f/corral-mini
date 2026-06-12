import pandas as pd

from corral_mini.load import load_task_registry, filter_to_tasks


def test_registry_is_task_level():
    reg = load_task_registry()
    total = sum(len(v) for v in reg.values())
    # 115 canonical tasks across 17 scopes (8 environments)
    assert total == 115
    assert reg["spectra-L1"] and reg["retro-L1"] and reg["afm-L1"]
    envs = {s.rsplit("-L", 1)[0] for s in reg}
    assert {"afm", "catalyst", "md", "ml", "resistor",
            "retro", "spectra", "wetlab"} == envs


def test_filter_to_tasks_drops_subtasks():
    reg = load_task_registry()
    keep_id = reg["retro-L1"][0]
    long = pd.DataFrame({
        "scope": ["retro-L1"] * 3,
        "item_id": [keep_id, keep_id + "-apply_template-1", "bogus_subtask"],
        "system": ["m|react"] * 3,
        "success": [True, False, True], "score": [1.0, 0.0, 1.0],
        "trial_id": [0, 0, 0],
    })
    out = filter_to_tasks(long)
    assert set(out["item_id"]) == {keep_id}
