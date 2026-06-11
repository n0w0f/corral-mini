import pandas as pd
from corral_mini.load import flatten_reports

REPORTS = pd.DataFrame(
    [
        {
            "model": "claude-4.5",
            "agent_type": "react",
            "environment": "spectra",
            "level": 1,
            "Tool Verbosity": "brief",
            "Task Results": {
                "uuidA": {"trials": [{"trial_id": 0, "success": True, "score": 1.0},
                                      {"trial_id": 1, "success": False, "score": 0.0}]},
                "uuidB": {"trials": [{"trial_id": 0, "success": False, "score": 0.0}]},
            },
        },
        {
            "model": "gpt-4o",
            "agent_type": "tool_calling",
            "environment": "spectra",
            "level": 1,
            "Tool Verbosity": "brief",
            "Task Results": {
                "uuidA": {"trials": [{"trial_id": 0, "success": False, "score": 0.0}]},
            },
        },
    ]
)


def test_flatten_produces_one_row_per_trial():
    long = flatten_reports(REPORTS)
    assert len(long) == 4


def test_flatten_builds_system_and_scope():
    long = flatten_reports(REPORTS)
    assert set(long["system"]) == {"claude-4.5|react", "gpt-4o|tool_calling"}
    assert set(long["scope"]) == {"spectra-L1"}


def test_flatten_has_contract_columns():
    long = flatten_reports(REPORTS)
    expected = {"model", "agent", "system", "environment", "level",
                "scope", "item_id", "trial_id", "success", "score"}
    assert expected.issubset(set(long.columns))


def test_flatten_handles_json_string_task_results():
    import json
    df = REPORTS.copy()
    df["Task Results"] = df["Task Results"].apply(json.dumps)
    long = flatten_reports(df)
    assert len(long) == 4
