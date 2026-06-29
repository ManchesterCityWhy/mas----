from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stackelberg.grouped_cem_stackelberg as grouped
from stackelberg.macro_regulator import (
    MacroRegulatorConfig,
    MacroRegulatorState,
    action_to_tax_targets,
    regulate_government_action,
    regulate_household_action,
)
from taxai_ext.policies import tax_targets_to_action


RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"


TRICKS = [
    {
        "id": "T0",
        "variant": "baseline_cem_execution",
        "macro": None,
        "tax_relief": False,
        "labor_boost": 0.0,
        "description": "No execution-time trick beyond the checked-in CEM policy.",
    },
    {
        "id": "T1",
        "variant": "resource_shield",
        "macro": MacroRegulatorConfig(
            name="resource_shield",
            countercyclical=False,
            fiscal_sustainability=False,
            automatic_stabilizer=False,
            resource_shield=True,
        ),
        "tax_relief": False,
        "labor_boost": 0.0,
        "description": "The best macro ablation variant: resource-feasibility shield.",
    },
    {
        "id": "T2",
        "variant": "resource_shield_no_smoothing",
        "macro": MacroRegulatorConfig(
            name="resource_shield_no_smoothing",
            countercyclical=False,
            fiscal_sustainability=False,
            automatic_stabilizer=False,
            resource_shield=True,
            tax_smoothing=0.0,
            spending_smoothing=0.0,
        ),
        "tax_relief": False,
        "labor_boost": 0.0,
        "description": "Shield without action smoothing, testing whether faster response helps.",
    },
    {
        "id": "T3",
        "variant": "resource_shield_high_smoothing",
        "macro": MacroRegulatorConfig(
            name="resource_shield_high_smoothing",
            countercyclical=False,
            fiscal_sustainability=False,
            automatic_stabilizer=False,
            resource_shield=True,
            tax_smoothing=0.65,
            spending_smoothing=0.75,
        ),
        "tax_relief": False,
        "labor_boost": 0.0,
        "description": "Shield with stronger smoothing, testing whether lower policy volatility helps.",
    },
    {
        "id": "T4",
        "variant": "growth_tax_relief",
        "macro": None,
        "tax_relief": True,
        "labor_boost": 0.0,
        "description": "When GDP is safely above target, reduce income and wealth tax slightly to preserve capital growth.",
    },
    {
        "id": "T5",
        "variant": "shield_growth_tax_relief",
        "macro": MacroRegulatorConfig(
            name="shield_growth_tax_relief",
            countercyclical=False,
            fiscal_sustainability=False,
            automatic_stabilizer=False,
            resource_shield=True,
        ),
        "tax_relief": True,
        "labor_boost": 0.0,
        "description": "Combine resource shield with growth-phase tax relief.",
    },
    {
        "id": "T6",
        "variant": "shield_late_labor_boost",
        "macro": MacroRegulatorConfig(
            name="shield_late_labor_boost",
            countercyclical=False,
            fiscal_sustainability=False,
            automatic_stabilizer=False,
            resource_shield=True,
        ),
        "tax_relief": False,
        "labor_boost": 0.012,
        "description": "Combine shield with a tiny late-horizon household labor boost.",
    },
]


def apply_growth_tax_relief(raw_action, panel: dict, gdp_target: float):
    targets = action_to_tax_targets(raw_action)
    gdp = float(panel.get("per_capita_gdp", 0.0))
    growth = float(panel.get("gdp_growth", 0.0))
    gini = max(float(panel.get("wealth_gini", 0.0)), float(panel.get("income_gini", 0.0)))
    growth_room = max(gdp / max(gdp_target, 1.0) - 1.0, 0.0)
    relief = min(0.16, 0.06 * growth_room + 0.30 * max(growth, 0.0))
    if gini > 0.58:
        relief *= 0.35
    targets = type(targets)(
        income_tau=max(0.001, targets.income_tau * (1.0 - relief)),
        income_xi=targets.income_xi,
        wealth_tau=max(0.001, targets.wealth_tau * (1.0 - 0.75 * relief)),
        wealth_xi=targets.wealth_xi,
        government_spending=targets.government_spending,
    )
    return tax_targets_to_action(targets)


@contextmanager
def patched_trick(spec: dict, gdp_target: float):
    original_government_action = grouped.government_action
    original_household_action = grouped.household_action
    state = MacroRegulatorState()
    latest_diagnostics: dict[str, float] = {}

    def trick_government_action(params, panel):
        raw_action = original_government_action(params, panel)
        action = raw_action
        macro = spec.get("macro")
        if macro is not None:
            action, diagnostics = regulate_government_action(raw_action, panel, state, macro, gdp_target)
            latest_diagnostics.clear()
            latest_diagnostics.update(diagnostics)
        if spec.get("tax_relief"):
            action = apply_growth_tax_relief(action, panel, gdp_target)
        return action

    def trick_household_action(params, private_obs, rng, time_fraction=0.0, gdp_gap_signal=0.0, resource_signal=0.0):
        actions, gids = original_household_action(params, private_obs, rng, time_fraction, gdp_gap_signal, resource_signal)
        macro = spec.get("macro")
        if macro is not None and macro.resource_shield:
            actions = regulate_household_action(actions, latest_diagnostics, enabled=True)
        boost = float(spec.get("labor_boost", 0.0))
        if boost > 0.0 and time_fraction >= 0.18:
            actions = actions.copy()
            actions[:, 1] = actions[:, 1] + boost
            actions = actions.clip(-0.99, 0.99)
        return actions, gids

    grouped.government_action = trick_government_action
    grouped.household_action = trick_household_action
    try:
        yield
    finally:
        grouped.government_action = original_government_action
        grouped.household_action = original_household_action


def run_one(spec: dict, args: argparse.Namespace, eval_seed: int) -> dict:
    params = grouped.load_policy_params(args.policy_path)
    if params is None:
        raise SystemExit(f"missing policy file: {args.policy_path}")
    grouped.set_global_seed(eval_seed)
    with patched_trick(spec, args.gdp_target):
        metrics, _, _ = grouped.run_episode(
            params=params,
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
    base = agg.loc[agg["id"] == "T0"].iloc[0]
    agg["gdp_delta_vs_base"] = agg["per_capita_gdp_mean"] - float(base["per_capita_gdp_mean"])
    agg["final_gdp_delta_vs_base"] = agg["final_per_capita_gdp_mean"] - float(base["final_per_capita_gdp_mean"])
    agg["score_delta_vs_base"] = agg["score_mean"] - float(base["score_mean"])
    agg["wealth_gini_delta_vs_base"] = agg["wealth_gini_mean"] - float(base["wealth_gini_mean"])
    return agg


def write_report(summary: pd.DataFrame, args: argparse.Namespace) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "execution_trick_sweep_results.md"
    ordered = summary.sort_values("id")
    best_score = ordered.sort_values("score_mean", ascending=False).iloc[0]
    best_gdp = ordered.sort_values("per_capita_gdp_mean", ascending=False).iloc[0]
    lines = [
        "# Execution Trick Sweep Results",
        "",
        "This sweep tests lightweight execution-time tricks on top of the checked-in CEM grouped Stackelberg policy. It does not retrain the policy.",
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
            "- Tricks that help here should be treated as execution-time policy controls. They are cheap to validate and good for analysis, but they are not substitutes for retraining.",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep lightweight execution-time tricks for the grouped Stackelberg policy.")
    parser.add_argument("--config", default="default")
    parser.add_argument("--task", default="gdp_gini")
    parser.add_argument("--n-households", type=int, default=10000)
    parser.add_argument("--episode-length", type=int, default=300)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[29])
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

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in TRICKS:
        for seed in args.eval_seeds:
            print(f"running {spec['id']} {spec['variant']} seed={seed}", flush=True)
            rows.append(run_one(spec, args, seed))

    episode_df = pd.DataFrame(rows)
    summary = aggregate(rows)
    episode_path = RESULTS_DIR / "execution_trick_sweep_episode_results.csv"
    summary_path = RESULTS_DIR / "execution_trick_sweep_summary.csv"
    episode_df.to_csv(episode_path, index=False)
    summary.to_csv(summary_path, index=False)
    report_path = write_report(summary, args)

    print(f"wrote {episode_path.relative_to(ROOT)}")
    print(f"wrote {summary_path.relative_to(ROOT)}")
    print(f"wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
