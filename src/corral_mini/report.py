"""Render the fidelity report markdown (spec §8)."""


def _metric_block(name: str, m: dict) -> str:
    diag = m.get("per_cell_diagnostic", {})
    return (
        f"### {name}\n\n"
        f"- Kendall tau (overall): {m['kendall_tau_overall']:.4f}\n"
        f"- Spearman (overall): {m['spearman_overall']:.4f}\n"
        f"- Ranking inversions: {m['inversions_overall']}\n"
        f"- Max |env delta|: {m['max_abs_env_delta']:.4f}\n"
        f"- Mean |env delta|: {m['mean_abs_env_delta']:.4f}\n"
        f"- Env×system pairs over size-aware tolerance: "
        f"{m['env_cells_over_tolerance']}/{m['n_env_cells']}\n"
        f"- (diagnostic) scope×system pairs over base tol: "
        f"{diag.get('cells_over_base_tol', 0)}/{diag.get('n_cells', 0)}, "
        f"max |Δ per pair| {diag.get('max_abs_cell_delta', 0.0):.4f}\n"
    )


def render_fidelity_report(report: dict, manifest: dict) -> str:
    verdict = "PASS" if report["passed"] else "FAIL"
    s = manifest["summary"]
    lines = [
        "# Corral-Mini Fidelity Report",
        "",
        f"**Verdict: {verdict}**  (tolerance = {report['tolerance']})",
        "",
        "## Size",
        "",
        f"- Tasks kept: {s['total_kept']} / {s['total_full']} "
        f"({s.get('keep_fraction')})",
        f"- Scopes: {s['n_scopes']}",
        "",
        "## Metrics",
        "",
        _metric_block("Pass@5 (hard gate)", report["pass_at_k"]),
        "",
        _metric_block("Average score (secondary)", report["avg_score"]),
    ]
    return "\n".join(lines)
