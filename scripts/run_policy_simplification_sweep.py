from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stackelberg.grouped_cem_stackelberg as grouped


RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"


def with_updates(params: grouped.PolicyParams, **updates: float) -> grouped.PolicyParams:
    payload = asdict(params)
    payload.update(updates)
    return grouped.PolicyParams(**payload)


def simplification_specs(base: grouped.PolicyParams) -> list[dict]:
    no_resource = dict(
        income_tau_resource=0.0,
        wealth_tau_resource=0.0,
        spending_resource=0.0,
        saving_resource=0.0,
        labor_resource=0.0,
    )
    no_household_heterogeneity = dict(
        saving_wealth=0.0,
        saving_productivity=0.0,
        saving_liquidity=0.0,
        labor_wealth=0.0,
        labor_productivity=0.0,
        labor_liquidity=0.0,
    )
    no_gini = dict(
        income_tau_gini=0.0,
        income_xi_gini=0.0,
        wealth_tau_gini=0.0,
        wealth_xi_gini=0.0,
        spending_gini=0.0,
    )
    return [
        {
            "id": "P0",
            "variant": "reference_cem_policy",
            "description": "Checked-in CEM policy.",
            "params": base,
        },
        {
            "id": "P1",
            "variant": "remove_resource_feedback",
            "description": "Remove resource-pressure feedback from government and household actions.",
            "params": with_updates(base, **no_resource),
        },
        {
            "id": "P2",
            "variant": "remove_household_heterogeneity",
            "description": "Remove wealth/productivity/liquidity heterogeneity from household follower response.",
            "params": with_updates(base, **no_household_heterogeneity),
        },
        {
            "id": "P3",
            "variant": "remove_resource_and_household_heterogeneity",
            "description": "Combine P1 and P2.",
            "params": with_updates(base, **no_resource, **no_household_heterogeneity),
        },
        {
            "id": "P4",
            "variant": "remove_gini_feedback",
            "description": "Remove government inequality feedback while keeping late/adaptive feedback.",
            "params": with_updates(base, **no_gini),
        },
        {
            "id": "P5",
            "variant": "growth_lean_no_resource",
            "description": "Remove resource feedback and lower late tax pressure slightly.",
            "params": with_updates(
                base,
                **no_resource,
                income_tau_late=max(base.income_tau_late - 0.006, -0.05),
                wealth_tau_late=max(base.wealth_tau_late - 0.020, -0.04),
            ),
        },
        {
            "id": "P6",
            "variant": "growth_lean_no_resource_no_heterogeneity",
            "description": "Combine P3 with slightly lower late tax pressure.",
            "params": with_updates(
                base,
                **no_resource,
                **no_household_heterogeneity,
                income_tau_late=max(base.income_tau_late - 0.006, -0.05),
                wealth_tau_late=max(base.wealth_tau_late - 0.020, -0.04),
            ),
        },
        {
            "id": "P7",
            "variant": "strong_late_tax_no_resource",
            "description": "Remove resource feedback but raise late tax pressure to test inequality/GDP balance.",
            "params": with_updates(
                base,
                **no_resource,
                income_tau_late=min(base.income_tau_late + 0.010, 0.08),
                wealth_tau_late=min(base.wealth_tau_late + 0.020, 0.07),
            ),
        },
    ]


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
        df.groupby(["id", "variant", "description"], as_index=False)
        .agg(
            **{f"{col}_mean": (col, "mean") for col in metric_cols},
            **{f"{col}_std": (col, "std") for col in metric_cols},
            completed_rate=("completed", "mean"),
            seed_count=("eval_seed", "count"),
        )
        .sort_values("id")
    )
    base = agg.loc[agg["id"] == "P0"].iloc[0]
    agg["gdp_delta_vs_base"] = agg["per_capita_gdp_mean"] - float(base["per_capita_gdp_mean"])
    agg["final_gdp_delta_vs_base"] = agg["final_per_capita_gdp_mean"] - float(base["final_per_capita_gdp_mean"])
    agg["welfare_delta_vs_base"] = agg["average_social_welfare_mean"] - float(base["average_social_welfare_mean"])
    agg["score_delta_vs_base"] = agg["score_mean"] - float(base["score_mean"])
    agg["wealth_gini_delta_vs_base"] = agg["wealth_gini_mean"] - float(base["wealth_gini_mean"])
    return agg


def write_report(summary: pd.DataFrame, args: argparse.Namespace) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "policy_simplification_sweep_results.md"
    ordered = summary.sort_values("id")
    best_score = ordered.sort_values("score_mean", ascending=False).iloc[0]
    best_gdp = ordered.sort_values("per_capita_gdp_mean", ascending=False).iloc[0]
    lines = [
        "# Policy Simplification Sweep Results",
        "",
        "This sweep tests whether the checked-in CEM policy contains redundant or over-conservative feedback terms. It modifies interpretable CEM parameters and evaluates without retraining.",
        "",
        f"Setting: `N={args.n_households}`, horizon `{args.episode_length}`, task `{args.task}`, seeds `{','.join(map(str, args.eval_seeds))}`.",
        "",
        "| ID | Variant | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP | Delta Score |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ordered.itertuples(index=False):
        lines.append(
            f"| {row.id} | {row.variant} | {row.years_mean:.1f} | "
            f"{row.per_capita_gdp_mean:,.2f} | {row.final_per_capita_gdp_mean:,.2f} | "
            f"{row.average_social_welfare_mean:,.2f} | {row.wealth_gini_mean:.4f} | "
            f"{row.gdp_delta_vs_base:,.2f} | {row.score_delta_vs_base:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Takeaways",
            "",
            f"- Best score: `{best_score['id']}` / `{best_score['variant']}` with score delta `{best_score['score_delta_vs_base']:.3f}`.",
            f"- Best GDP: `{best_gdp['id']}` / `{best_gdp['variant']}` with GDP delta `{best_gdp['gdp_delta_vs_base']:,.2f}`.",
            "- These are post-hoc parameter simplifications, so they are useful as analysis and candidate policies for a future CEM warm start.",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep interpretable simplifications of the grouped CEM policy.")
    parser.add_argument("--config", default="default")
    parser.add_argument("--task", default="gdp_gini")
    parser.add_argument("--n-households", type=int, default=10000)
    parser.add_argument("--episode-length", type=int, default=300)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[29, 31, 37])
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

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in simplification_specs(base):
        for seed in args.eval_seeds:
            print(f"running {spec['id']} {spec['variant']} seed={seed}", flush=True)
            rows.append(run_one(spec, args, seed))

    episode_df = pd.DataFrame(rows)
    summary = aggregate(rows)
    episode_path = RESULTS_DIR / "policy_simplification_sweep_episode_results.csv"
    summary_path = RESULTS_DIR / "policy_simplification_sweep_summary.csv"
    episode_df.to_csv(episode_path, index=False)
    summary.to_csv(summary_path, index=False)
    report_path = write_report(summary, args)

    print(f"wrote {episode_path.relative_to(ROOT)}")
    print(f"wrote {summary_path.relative_to(ROOT)}")
    print(f"wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
