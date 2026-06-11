import pandas as pd
from corral_mini.load import load_reports_cached

def test_load_reports_cached_reads_local_jsonl(tmp_path):
    cache = tmp_path / "reports.jsonl"
    df = pd.DataFrame([{"model": "m", "agent_type": "react", "environment": "spectra",
                        "level": 1, "Task Results": {"u": {"trials": [{"success": True, "score": 1.0}]}}}])
    df.to_json(cache, orient="records", lines=True)
    out = load_reports_cached(cache_path=cache)
    assert len(out) == 1
    assert out.iloc[0]["model"] == "m"
