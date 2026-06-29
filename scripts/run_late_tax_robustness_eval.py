from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stackelberg.grouped_cem_stackelberg as grouped
from scripts.run_late_tax_grid_sweep import variant_specs


RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"


DEFAULT_CANDIDATES = ["L0", "L14", "L16", "L1"]


def run_one(spec: dict, args: argparse.Namespace, eval_seed: int) -> dict:
    grouped.set_global_seed(eval_seed)
    metrics, _, _ = grouped.run_episode(
        params=spec["params"],
        config=args.config,
        n_households=args.n_households,
        task=args.task,
        seed=eval_seed,
        episode_length=args.episode_length,
        collect=False,
        normalize_productivity=args.normalize_productivity,
        productivity_target=args.productivity_target,
        welfare_aggregation=args.welfare_aggregation,
    )
    score_args = SimpleNamespace(
        train_episode_length=args.episode_length,
        gdp_target=args.gdp_target,
        welfare_target=args.welfare_target,
    )
    return {
        "id": spec["id"],
        "variant": spec["variant"],
        "description": spec["description"],
        "income_tau_late_delta": spec["income_tau_late_delta"],
        "wealth_tau_late_delta": spec["wealth_tau_late_delta"],
        "income_tau_late": spec["params"].income_tau_late,
        "wealth_tau_late": spec["params"].wealth_tau_late,
        "eval_seed": eval_seed,
        "score": grouped.score_metrics(metrics, score_args),
        **metrics,
    }


def aggregate(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metric_cols = [
        "score",
        "years",
        "average_social_welfare",
        "mean_household_utility",
        "per_capita_gdp",
        "final_per_capita_gdp",
        "wealth_gini",
        "income_gini",
        "mean_saving",
        "mean_labor",
    ]
    agg = (
        df.groupby(
            [
                "id",
                "variant",
                "description",
                "income_tau_late_delta",
                "wealth_tau_late_delta",
                "income_tau_late",
                "wealth_tau_late",
            ],
            as_index=False,
        )
        .agg(
            **{f"{col}_mean": (col, "mean") for col in metric_cols},
            **{f"{col}_std": (col, "std") for col in metric_cols},
            completed_rate=("completed", "mean"),
            seed_count=("eval_seed", "count"),
        )
        .sort_values("id")
    )
    base = agg.loc[agg["id"] == "L0"].iloc[0]
    agg["gdp_delta_vs_base"] = agg["per_capita_gdp_mean"] - float(base["per_capita_gdp_mean"])
    agg["final_gdp_delta_vs_base"] = agg["final_per_capita_gdp_mean"] - float(base["final_per_capita_gdp_mean"])
    agg["welfare_delta_vs_base"] = agg["average_social_welfare_mean"] - float(base["average_social_welfare_mean"])
    agg["score_delta_vs_base"] = agg["score_mean"] - float(base["score_mean"])
    agg["wealth_gini_delta_vs_base"] = agg["wealth_gini_mean"] - float(base["wealth_gini_mean"])
    return agg


def write_report(summary: pd.DataFrame, args: argparse.Namespace) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "late_tax_robustness_eval_results.md"
    ordered = summary.sort_values("score_mean", ascending=False)
    best_score = ordered.iloc[0]
    best_gdp = summary.sort_values("per_capita_gdp_mean", ascending=False).iloc[0]
    best_welfare = summary.sort_values("average_social_welfare_mean", ascending=False).iloc[0]
    best_gini = summary.sort_values("wealth_gini_mean", ascending=True).iloc[0]
    lines = [
        "# Late Tax Robustness Evaluation Results",
        "",
        "This follow-up reruns the most informative late-tax candidates with more evaluation seeds. It checks whether the three-seed grid conclusions are stable.",
        "",
        f"Setting: `N={args.n_households}`, horizon `{args.episode_length}`, task `{args.task}`, seeds `{','.join(map(str, args.eval_seeds))}`.",
        "",
        "| ID | Variant | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP | Delta Welfare | Delta Score |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ordered.itertuples(index=False):
        lines.append(
            f"| {row.id} | {row.variant} | {row.years_mean:.1f} | "
            f"{row.per_capita_gdp_mean:,.2f} | {row.final_per_capita_gdp_mean:,.2f} | "
            f"{row.average_social_welfare_mean:,.2f} | {row.wealth_gini_mean:.4f} | "
            f"{row.gdp_delta_vs_base:,.2f} | {row.welfare_delta_vs_base:,.2f} | "
            f"{row.score_delta_vs_base:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Takeaways",
            "",
            f"- Best robust score: `{best_score['id']}` / `{best_score['variant']}` with score delta `{best_score['score_delta_vs_base']:.4f}`.",
            f"- Best robust GDP: `{best_gdp['id']}` / `{best_gdp['variant']}` with GDP delta `{best_gdp['gdp_delta_vs_base']:,.2f}`.",
            f"- Best robust welfare: `{best_welfare['id']}` / `{best_welfare['variant']}` with welfare delta `{best_welfare['welfare_delta_vs_base']:,.2f}`.",
            f"- Lowest robust wealth Gini: `{best_gini['id']}` / `{best_gini['variant']}` with Gini delta `{best_gini['wealth_gini_delta_vs_base']:.4f}`.",
            "- The robustness check should be interpreted as policy analysis. It does not replace the checked-in CEM policy unless a candidate improves the preferred objective clearly and consistently.",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun selected late-tax candidates with more seeds.")
    parser.add_argument("--config", default="default")
    parser.add_argument("--task", default="gdp_gini")
    parser.add_argument("--n-households", type=int, default=10000)
    parser.add_argument("--episode-length", type=int, default=300)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[29, 31, 37, 41, 43, 47, 53])
    parser.add_argument("--candidate-ids", nargs="+", default=DEFAULT_CANDIDATES)
    parser.add_argument("--gdp-target", type=float, default=10_000_000.0)
    parser.add_argument("--welfare-target", type=float, default=200_000.0)
    parser.add_argument("--welfare-aggregation", choices=["average", "cumulative"], default="cumulative")
    parser.add_argument("--normalize-productivity", action="store_true", default=True)
    parser.add_argument("--no-normalize-productivity", dest="normalize_productivity", action="store_false")
    parser.add_argument("--productivity-target", type=float, default=None)
    parser.add_argument(
        "--policy-path",
        type=Path,
        default=ROOT / "stackelberg" / "models" / "grouped_stackelberg_cem300_10000" / "best_policy.json",
    )
    args = parser.parse_args()

    base = grouped.load_policy_params(args.policy_path)
    if base is None:
        raise SystemExit(f"missing policy file: {args.policy_path}")
    specs_by_id = {spec["id"]: spec for spec in variant_specs(base)}
    missing = [item for item in args.candidate_ids if item not in specs_by_id]
    if missing:
        raise SystemExit(f"unknown candidate ids: {missing}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for candidate_id in args.candidate_ids:
        spec = specs_by_id[candidate_id]
        for seed in args.eval_seeds:
            print(f"running {spec['id']} {spec['variant']} seed={seed}", flush=True)
            rows.append(run_one(spec, args, seed))

    episode_df = pd.DataFrame(rows)
    summary = aggregate(rows)
    episode_path = RESULTS_DIR / "late_tax_robustness_eval_episode_results.csv"
    summary_path = RESULTS_DIR / "late_tax_robustness_eval_summary.csv"
    episode_df.to_csv(episode_path, index=False)
    summary.to_csv(summary_path, index=False)
    report_path = write_report(summary, args)

    print(f"wrote {episode_path.relative_to(ROOT)}")
    print(f"wrote {summary_path.relative_to(ROOT)}")
    print(f"wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
