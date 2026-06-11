"""End-to-end corral-mini pipeline CLI."""
from pathlib import Path
import fire
from loguru import logger

from corral_mini.load import load_reports_cached, flatten_reports
from corral_mini.itemstats import compute_item_stats
from corral_mini.sample import select_items
from corral_mini.validate import validate_fidelity
from corral_mini.manifest import build_manifest, write_manifest
from corral_mini.report import render_fidelity_report
from corral_mini.figures import plot_cell_scatter, plot_score_delta_bars


def run_pipeline(
    cache_path: str = "data/reports.jsonl",
    output_dir: str = "results",
    verbosity: str | None = "workflow",
    frac: float = 0.25,
    protect_max: int = 30,
    min_env_keep: int | None = None,
    method: str = "random",
    tolerance: float = 0.05,
    seed: int = 20260611,
) -> dict:
    """Run load → stats → select → validate → manifest → report → figures.

    verbosity defaults to the canonical "workflow" condition; pass None to pool
    all verbosities (not recommended — mixes experimental conditions).
    method is "random" (Approach B, default) or "discrimination" (Approach A).
    min_env_keep is the per-environment floor for kept envs (defaults to
    protect_max, so every kept env is at least as large as a protected one).
    """
    output_dir = Path(output_dir)
    reports = load_reports_cached(Path(cache_path))
    long = flatten_reports(reports, verbosity=verbosity)

    stats = compute_item_stats(long)
    selected = select_items(stats, frac=frac, protect_max=protect_max,
                            min_env_keep=min_env_keep, method=method, seed=seed)

    # filter on (scope, item_id) pairs: item_ids can repeat across scopes
    selected_pairs = set(zip(selected["scope"], selected["item_id"]))
    mini = long[
        long.apply(lambda r: (r["scope"], r["item_id"]) in selected_pairs, axis=1)
    ]

    report = validate_fidelity(long, mini, tolerance=tolerance)

    full_counts = long.groupby("scope")["item_id"].nunique().to_dict()
    manifest = build_manifest(selected, full_counts)
    write_manifest(manifest, output_dir / "manifest" / "corral_mini_tasks.json")

    md = render_fidelity_report(report, manifest)
    report_path = output_dir / "report" / "fidelity_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md)

    fig_dir = output_dir / "figures"
    plot_cell_scatter(long, mini, fig_dir / "cell_scatter_pass_at_k.png", "pass_at_k")
    plot_score_delta_bars(long, mini, fig_dir / "score_delta_bars_pass_at_k.png",
                          "pass_at_k", tolerance)

    verdict = "PASS" if report["passed"] else "FAIL"
    logger.info(f"Fidelity gate: {verdict}  "
                f"(kept {manifest['summary']['total_kept']}/"
                f"{manifest['summary']['total_full']})")
    return report


if __name__ == "__main__":
    fire.Fire(run_pipeline)
