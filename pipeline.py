"""End-to-end corral-mini pipeline CLI."""
from pathlib import Path
import fire
from loguru import logger

from corral_mini.load import load_reports_cached, flatten_reports, filter_to_tasks
from corral_mini.itemstats import compute_item_stats
from corral_mini.sample import select_items, select_global_uniform
from corral_mini.validate import validate_fidelity
from corral_mini.manifest import build_manifest, write_manifest
from corral_mini.report import render_fidelity_report
from corral_mini.figures import (
    plot_score_delta_bars_seeded,
    plot_score_heatmaps,
    plot_tolerance_distribution,
    plot_strategy_scatter,
)

_STRATEGY_NAMES = {"uniform": "uniform random", "random": "stratified random (B)",
                   "discrimination": "discrimination (A)"}


def _mini_from_selection(long, selected):
    """Subset the long per-trial table to the selected (scope, item_id) pairs."""
    pairs = set(zip(selected["scope"], selected["item_id"]))
    return long[long.apply(lambda r: (r["scope"], r["item_id"]) in pairs, axis=1)]


def _compare_strategies(long, stats, frac, protect_max, min_env_keep, tolerance, seed):
    """Run each selection strategy; return (summary, mini_by_strategy) for plotting.

    Includes a naive ``global uniform`` baseline (samples frac of ALL items, no
    env structure) to show what the protection/budget machinery buys.
    """
    summary, minis = {}, {}
    selections = {
        label: select_items(stats, frac=frac, protect_max=protect_max,
                            min_env_keep=min_env_keep, method=method, seed=seed)
        for method, label in _STRATEGY_NAMES.items()
    }
    selections["global uniform"] = select_global_uniform(stats, frac=frac, seed=seed)

    for label, sel in selections.items():
        mini = _mini_from_selection(long, sel)
        minis[label] = mini
        pak = validate_fidelity(long, mini, tolerance=tolerance)["pass_at_k"]
        summary[label] = {
            "mean_env_delta": pak["mean_abs_env_delta"],
            "max_env_delta": pak["max_abs_env_delta"],
            "inversions": pak["inversions_overall"],
            "kendall_tau": pak["kendall_tau_overall"],
        }
    return summary, minis


def _minis_across_seeds(long, stats, frac, protect_max, min_env_keep, method, seeds):
    """Mini per-trial frames for the default method across several seeds."""
    out = []
    for s in seeds:
        sel = select_items(stats, frac=frac, protect_max=protect_max,
                           min_env_keep=min_env_keep, method=method, seed=s)
        out.append(_mini_from_selection(long, sel))
    return out


def run_pipeline(
    cache_path: str = "data/reports.jsonl",
    output_dir: str = "results",
    verbosity: str | None = "workflow",
    frac: float = 0.50,
    protect_max: int = 10,
    min_env_keep: int | None = None,
    method: str = "random",
    tolerance: float = 0.05,
    seed: int = 20260611,
    seed_sweep: tuple = (1, 7, 13, 42, 99, 20260611, 2024, 555, 7777, 31415),
    task_filter: bool = True,
) -> dict:
    """Run load → task-filter → stats → select → validate → manifest → report → figures.

    Operates at **task granularity**: the raw reports are filtered to the
    canonical task registry (parent tasks, not subtasks) — 115 tasks total.
    The 5 small environments (afm, catalyst, md, ml, resistor; each ≤6 tasks)
    are protected whole by ``protect_max=10``; the 3 large ones (retro, spectra,
    wetlab) absorb the cut to land the benchmark-level budget near ``frac``.

    verbosity defaults to the canonical "workflow" condition; pass None to pool
    all verbosities (not recommended — mixes experimental conditions).
    method is "random" (Approach B, default) or "discrimination" (Approach A).
    min_env_keep is the per-environment floor for kept envs (defaults to
    protect_max, so every kept env is at least as large as a protected one).
    seed_sweep is the set of seeds used for the seed-averaged fidelity figure.
    """
    output_dir = Path(output_dir)
    reports = load_reports_cached(Path(cache_path))
    long = flatten_reports(reports, verbosity=verbosity)
    if task_filter:
        long = filter_to_tasks(long)

    stats = compute_item_stats(long)
    selected = select_items(stats, frac=frac, protect_max=protect_max,
                            min_env_keep=min_env_keep, method=method, seed=seed)

    # filter on (scope, item_id) pairs: item_ids can repeat across scopes
    mini = _mini_from_selection(long, selected)

    report = validate_fidelity(long, mini, tolerance=tolerance)

    full_counts = long.groupby("scope")["item_id"].nunique().to_dict()
    manifest = build_manifest(selected, full_counts)
    write_manifest(manifest, output_dir / "manifest" / "corral_mini_tasks.json")

    md = render_fidelity_report(report, manifest)
    report_path = output_dir / "report" / "fidelity_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md)

    # Four figures, each answering a distinct question:
    fig_dir = output_dir / "figures"

    # 1. Headline result: seed-averaged per-env fidelity vs each env's tolerance.
    seed_minis = _minis_across_seeds(long, stats, frac, protect_max,
                                     min_env_keep, method, list(seed_sweep))
    plot_score_delta_bars_seeded(long, seed_minis,
                                 fig_dir / "score_delta_bars_seeded.png",
                                 "pass_at_k", tolerance)

    # 2. Why this method: faceted full-vs-mini scatter across selection strategies.
    _, minis_by_strategy = _compare_strategies(
        long, stats, frac, protect_max, min_env_keep, tolerance, seed)
    plot_strategy_scatter(long, minis_by_strategy,
                          fig_dir / "strategy_scatter.png", "pass_at_k")

    # 3. Where residual change lives: full vs mini score heatmaps (scope×system).
    plot_score_heatmaps(long, mini, fig_dir / "score_heatmaps.png", "pass_at_k")

    # 4. How the gate scales: per-env size-aware tolerances used.
    plot_tolerance_distribution(selected, fig_dir / "tolerance_distribution.png",
                                base_tol=tolerance)

    verdict = "PASS" if report["passed"] else "FAIL"
    logger.info(f"Fidelity gate: {verdict}  "
                f"(kept {manifest['summary']['total_kept']}/"
                f"{manifest['summary']['total_full']})")
    return report


if __name__ == "__main__":
    fire.Fire(run_pipeline)
