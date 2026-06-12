"""CLI: compare a fresh model run's full-suite vs corral-mini scores.

Usage:
    python -m corral_mini.compare_cli \
        --reports_dir=/path/to/reports \
        --manifest=results/manifest/corral_mini_tasks.json \
        --output_dir=results
"""
from pathlib import Path

import fire
from loguru import logger

from .newrun import load_new_run
from .compare_run import compare_full_vs_mini, render_comparison_md
from .figures import plot_full_vs_mini_run


def main(reports_dir: str,
         manifest: str = "results/manifest/corral_mini_tasks.json",
         output_dir: str = "results",
         model_label: str = "deepseek.v3.2") -> None:
    out = Path(output_dir)
    full = load_new_run(reports_dir, model_label=model_label)
    result = compare_full_vs_mini(full, manifest)

    slug = model_label.split(".")[0]  # e.g. 'deepseek'
    md_path = out / "report" / f"{slug}_full_vs_mini.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_comparison_md(result, model_label))

    fig_path = out / "figures" / f"{slug}_full_vs_mini.png"
    plot_full_vs_mini_run(result, fig_path, model_label)

    pak = result["metrics"]["pass_at_k"]
    logger.success(
        f"{model_label}: rank {'kept' if pak['ranking_preserved'] else 'CHANGED'} "
        f"(τ={pak['kendall_tau']:.2f}), mean|Δ Pass@5|={pak['mean_abs_env_delta']:.3f}. "
        f"Wrote {md_path} and {fig_path}"
    )


if __name__ == "__main__":
    fire.Fire(main)
