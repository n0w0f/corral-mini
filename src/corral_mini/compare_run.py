"""Compare a fresh model's full-suite vs corral-mini scores (and ranking).

This is the out-of-sample test of corral-mini: a model that was *not* among the
6 systems the subset was selected from is benchmarked on the full task set for
the 3 large environments, and we ask whether scoring only the corral-mini subset
reproduces (a) the per-environment scores and (b) the react-vs-tool_calling
ranking.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from .metrics import cell_metric


def _env_of(scope: str) -> str:
    return scope.rsplit("-L", 1)[0]


def _env_system_scores(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Item-weighted env-level mean of ``metric`` per (env, system)."""
    cm = cell_metric(df, metric).rename("v").reset_index()
    cm["env"] = cm["scope"].map(_env_of)
    n = df.groupby(["scope", "system"])["item_id"].nunique().rename("n").reset_index()
    cm = cm.merge(n, on=["scope", "system"])
    g = (cm.groupby(["env", "system"])
           .apply(lambda x: float((x["v"] * x["n"]).sum() / x["n"].sum()),
                  include_groups=False)
           .rename("score").reset_index())
    return g


def _overall_scores(df: pd.DataFrame, metric: str) -> pd.Series:
    """Item-weighted overall mean of ``metric`` per system (macro-fair across items)."""
    item = (df.groupby(["scope", "system", "item_id"])
              .apply(lambda t: float(t["success"].any()) if metric == "pass_at_k"
                     else float(t["score"].mean()), include_groups=False)
              .rename("v").reset_index())
    return item.groupby("system")["v"].mean()


def compare_full_vs_mini(full: pd.DataFrame, manifest_path: str | Path,
                         metrics=("pass_at_k", "avg_score")) -> dict:
    """Compute full-vs-mini scores and ranking for one model's run.

    ``full`` is the model's full-suite long per-trial table (large envs).
    Returns a dict with per-metric env×system tables, overall per-system scores,
    Kendall tau on the system ranking, and inversion count.
    """
    scopes = json.loads(Path(manifest_path).read_text())["scopes"]
    sel = {(s, t) for s, d in scopes.items() for t in d["item_ids"]}
    mini = full[full.apply(lambda r: (r["scope"], r["item_id"]) in sel, axis=1)].reset_index(drop=True)

    out: dict = {"coverage": {}, "metrics": {}}
    for scope in sorted(full["scope"].unique()):
        out["coverage"][scope] = {
            "full": int(full[full.scope == scope]["item_id"].nunique()),
            "mini": int(mini[mini.scope == scope]["item_id"].nunique()),
        }

    for metric in metrics:
        f = _env_system_scores(full, metric)
        m = _env_system_scores(mini, metric)
        es = f.merge(m, on=["env", "system"], suffixes=("_full", "_mini"))
        es["abs_delta"] = (es["score_mini"] - es["score_full"]).abs()

        of = _overall_scores(full, metric)
        om = _overall_scores(mini, metric)
        systems = sorted(of.index)
        tau = (kendalltau([of[s] for s in systems], [om[s] for s in systems]).statistic
               if len(systems) > 1 else 1.0)
        order_full = of.sort_values(ascending=False).index.tolist()
        order_mini = om.sort_values(ascending=False).index.tolist()

        out["metrics"][metric] = {
            "env_system": es,
            "overall_full": of, "overall_mini": om,
            "mean_abs_env_delta": float(es["abs_delta"].mean()),
            "max_abs_env_delta": float(es["abs_delta"].max()),
            "kendall_tau": float(tau),
            "ranking_preserved": order_full == order_mini,
            "order_full": order_full, "order_mini": order_mini,
        }
    out["mini"] = mini
    out["full"] = full
    return out


def render_comparison_md(result: dict, model_label: str) -> str:
    """Markdown report of the full-vs-mini comparison for one model."""
    lines = [f"# Corral-mini out-of-sample check — `{model_label}`", "",
             "A model **not** among the 6 systems corral-mini was selected from, "
             "benchmarked on the full task set of the 3 large environments. "
             "Does scoring only the corral-mini subset reproduce the full result?", ""]

    cov = result["coverage"]
    tot_f = sum(v["full"] for v in cov.values())
    tot_m = sum(v["mini"] for v in cov.values())
    lines += ["## Coverage", "",
              f"Full: **{tot_f}** tasks → mini: **{tot_m}** tasks "
              f"({100*tot_m/tot_f:.0f}%).", "",
              "| scope | full | mini |", "|---|---|---|"]
    for s in sorted(cov):
        lines.append(f"| {s} | {cov[s]['full']} | {cov[s]['mini']} |")
    lines.append("")

    for metric, label in [("pass_at_k", "Pass@5"), ("avg_score", "Average Score")]:
        if metric not in result["metrics"]:
            continue
        d = result["metrics"][metric]
        lines += [f"## {label}", "",
                  f"- Ranking (react vs tool_calling): **{'preserved' if d['ranking_preserved'] else 'CHANGED'}** "
                  f"(Kendall τ = {d['kendall_tau']:.2f})",
                  f"- Mean \\|Δ\\| per environment: **{d['mean_abs_env_delta']:.3f}**  "
                  f"(max {d['max_abs_env_delta']:.3f})", "",
                  "| env | system | full | mini | Δ |", "|---|---|---|---|---|"]
        es = d["env_system"].sort_values(["env", "system"])
        for r in es.itertuples():
            lines.append(f"| {r.env} | {r.system.split('|')[1]} | "
                         f"{r.score_full:.3f} | {r.score_mini:.3f} | "
                         f"{r.score_mini - r.score_full:+.3f} |")
        of, om = d["overall_full"], d["overall_mini"]
        lines += ["", "**Overall (item-weighted, macro over scopes):**", "",
                  "| system | full | mini |", "|---|---|---|"]
        for s in of.sort_values(ascending=False).index:
            lines.append(f"| {s.split('|')[1]} | {of[s]:.3f} | {om[s]:.3f} |")
        lines.append("")
    return "\n".join(lines)
