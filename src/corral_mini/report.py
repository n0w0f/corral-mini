"""Render the fidelity report markdown (spec §8)."""


def _metric_block(name: str, m: dict) -> str:
    return (
        f"### {name}\n\n"
        f"- Kendall tau (overall): {m['kendall_tau_overall']:.4f}\n"
        f"- Spearman (overall): {m['spearman_overall']:.4f}\n"
        f"- Ranking inversions: {m['inversions_overall']}\n"
        f"- Max |cell delta|: {m['max_abs_cell_delta']:.4f}\n"
        f"- Mean |cell delta|: {m['mean_abs_cell_delta']:.4f}\n"
        f"- Cells over tolerance: {m['cells_over_tolerance']}\n"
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
