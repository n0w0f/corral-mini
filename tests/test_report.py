from pathlib import Path
from corral_mini.report import render_fidelity_report

def _metric(env_over=0):
    return {
        "kendall_tau_overall": 1.0, "spearman_overall": 1.0,
        "inversions_overall": 0,
        "max_abs_env_delta": 0.03, "mean_abs_env_delta": 0.01,
        "env_cells_over_tolerance": env_over, "n_env_cells": 16,
        "per_cell_diagnostic": {"max_abs_cell_delta": 0.25,
                                "mean_abs_cell_delta": 0.1,
                                "cells_over_base_tol": 30, "n_cells": 48},
    }


REPORT = {
    "tolerance": 0.05, "tie_eps": 0.01, "passed": True,
    "pass_at_k": _metric(),
    "avg_score": _metric(),
}
MANIFEST = {"summary": {"total_kept": 30, "total_full": 120, "keep_fraction": 0.25, "n_scopes": 8}}


def test_render_includes_verdict_and_counts():
    md = render_fidelity_report(REPORT, MANIFEST)
    assert "PASS" in md
    assert "30" in md and "120" in md
    assert "Kendall" in md


def test_render_marks_fail():
    bad = {**REPORT, "passed": False}
    md = render_fidelity_report(bad, MANIFEST)
    assert "FAIL" in md
