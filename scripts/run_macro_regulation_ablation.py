from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stackelberg.grouped_cem_stackelberg as grouped
from stackelberg.macro_regulator import (
    MACRO_REGULATOR_CONFIGS,
    MacroRegulatorState,
    regulate_government_action,
    regulate_household_action,
)


RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"
REPORT_DIR = ROOT / "report"


@contextmanager
def patched_macro_regulator(config_name: str, gdp_target: float):
    original_government_action = grouped.government_action
    original_household_action = grouped.household_action
    config = MACRO_REGULATOR_CONFIGS[config_name]
    state = MacroRegulatorState()
    latest_diagnostics: dict[str, float] = {}

    def macro_government_action(params, panel):
        panel = dict(panel)
        panel.setdefault("n_households", 1)
        raw_action = original_government_action(params, panel)
        if config.name == "none":
            return raw_action
        regulated, diagnostics = regulate_government_action(raw_action, panel, state, config, gdp_target)
        latest_diagnostics.clear()
        latest_diagnostics.update(diagnostics)
        return regulated

    def macro_household_action(params, private_obs, rng, time_fraction=0.0, gdp_gap_signal=0.0, resource_signal=0.0):
        actions, gids = original_household_action(params, private_obs, rng, time_fraction, gdp_gap_signal, resource_signal)
        actions = regulate_household_action(actions, latest_diagnostics, enabled=config.resource_shield)
        return actions, gids

    grouped.government_action = macro_government_action
    grouped.household_action = macro_household_action
    try:
        yield
    finally:
        grouped.government_action = original_government_action
        grouped.household_action = original_household_action


def variant_specs() -> list[dict[str, str]]:
    return [
        {
            "id": "M0",
            "variant": "no_extra_macro_regulation",
            "config": "none",
            "description": "原始 CEM grouped Stackelberg 策略，不额外加入宏观调控层。",
            "expected_effect": "作为参考；已有 GDP/Gini/time/resource 反馈，但没有独立宏观调控层。",
        },
        {
            "id": "M1",
            "variant": "countercyclical_fiscal_rule",
            "config": "countercyclical",
            "description": "逆周期财政规则：低于 GDP 目标或增长下行时降税增支，过热时升税减支。",
            "expected_effect": "预期降低 GDP 下行风险，提高最终 GDP 或完成稳定性。",
        },
        {
            "id": "M2",
            "variant": "debt_sustainability_rule",
            "config": "fiscal",
            "description": "财政可持续规则：根据债务/GDP 压力提高税收并压低政府支出。",
            "expected_effect": "预期降低过度支出和资源压力，但可能牺牲短期 GDP。",
        },
        {
            "id": "M3",
            "variant": "automatic_stabilizer",
            "config": "stabilizer",
            "description": "自动稳定器：当不平等或底部收入压力升高时提高再分配税收和支出。",
            "expected_effect": "预期改善分配指标，但可能和增长目标存在权衡。",
        },
        {
            "id": "M4",
            "variant": "resource_feasibility_shield",
            "config": "shield",
            "description": "资源可行性 shield：消费/GDP 压力升高时压低政府支出并诱导更高储蓄。",
            "expected_effect": "预期降低提前终止风险，是对 MADDPG 失败模式的显式防护。",
        },
        {
            "id": "M5",
            "variant": "full_macro_regulation_layer",
            "config": "full",
            "description": "完整宏观调控层：逆周期、财政可持续、自动稳定器和资源 shield 同时启用。",
            "expected_effect": "预期获得更稳健的长期表现，若 GDP 不升高，也应改善波动/安全解释性。",
        },
    ]


def run_one(spec: dict, args: argparse.Namespace, eval_seed: int) -> dict:
    params = grouped.load_policy_params(args.policy_path)
    if params is None:
        raise SystemExit(f"missing policy file: {args.policy_path}")
    grouped.set_global_seed(eval_seed)
    with patched_macro_regulator(spec["config"], args.gdp_target):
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
        "config": spec["config"],
        "description": spec["description"],
        "expected_effect": spec["expected_effect"],
        "eval_seed": eval_seed,
        "score": grouped.score_metrics(metrics, score_args),
        **metrics,
    }


def aggregate(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metric_cols = [
        "score",
        "years",
        "gov_reward",
        "average_social_welfare",
        "average_raw_social_welfare",
        "total_social_welfare",
        "mean_household_utility",
        "per_capita_gdp",
        "final_per_capita_gdp",
        "wealth_gini",
        "income_gini",
        "mean_saving",
        "mean_labor",
    ]
    agg = (
        df.groupby(["id", "variant", "config", "description", "expected_effect"], as_index=False)
        .agg(
            **{f"{col}_mean": (col, "mean") for col in metric_cols},
            **{f"{col}_std": (col, "std") for col in metric_cols},
            completed_rate=("completed", "mean"),
            seed_count=("eval_seed", "count"),
        )
        .sort_values("id")
    )
    baseline = agg.loc[agg["id"] == "M0"].iloc[0]
    agg["gdp_delta_vs_base"] = agg["per_capita_gdp_mean"] - float(baseline["per_capita_gdp_mean"])
    agg["final_gdp_delta_vs_base"] = agg["final_per_capita_gdp_mean"] - float(baseline["final_per_capita_gdp_mean"])
    agg["welfare_delta_vs_base"] = agg["average_social_welfare_mean"] - float(baseline["average_social_welfare_mean"])
    agg["score_delta_vs_base"] = agg["score_mean"] - float(baseline["score_mean"])
    agg["wealth_gini_delta_vs_base"] = agg["wealth_gini_mean"] - float(baseline["wealth_gini_mean"])
    return agg


def make_figure(summary: pd.DataFrame) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ordered = summary.sort_values("id")
    labels = ordered["id"].tolist()
    colors = ["#2f6fbb" if item == "M0" else "#318f7a" for item in labels]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    plots = [
        ("per_capita_gdp_mean", "Average per-capita GDP"),
        ("final_per_capita_gdp_mean", "Final per-capita GDP"),
        ("average_social_welfare_mean", "Average social welfare"),
        ("wealth_gini_mean", "Wealth Gini"),
    ]
    for ax, (col, title) in zip(axes.reshape(-1), plots):
        ax.bar(labels, ordered[col].astype(float), color=colors)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Macro regulation layer ablations", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_DIR / "macro_regulation_ablation_results.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def write_report(summary: pd.DataFrame, figure_path: Path, args: argparse.Namespace) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = summary.sort_values("id")
    base = ordered.loc[ordered["id"] == "M0"].iloc[0]
    best_score = ordered.sort_values("score_mean", ascending=False).iloc[0]
    best_gdp = ordered.sort_values("per_capita_gdp_mean", ascending=False).iloc[0]
    out = REPORT_DIR / "macro_regulation_ablation_results.md"
    lines = [
        "# Macro Regulation Ablation Results",
        "",
        "This evaluation adds an explicit macro regulation layer on top of the checked-in grouped Stackelberg CEM policy. The regulator does not retrain the policy; it modifies government actions at execution time using macroeconomic signals.",
        "",
        f"Setting: `N={args.n_households}`, horizon `{args.episode_length}`, task `{args.task}`, seeds `{','.join(map(str, args.eval_seeds))}`.",
        f"Figure: `{figure_path.relative_to(ROOT)}`.",
        "",
        "| ID | Variant | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP | Delta Score | Interpretation |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in ordered.itertuples(index=False):
        lines.append(
            f"| {row.id} | {row.variant} | {row.years_mean:.1f} | "
            f"{row.per_capita_gdp_mean:,.2f} | {row.final_per_capita_gdp_mean:,.2f} | "
            f"{row.average_social_welfare_mean:,.2f} | {row.wealth_gini_mean:.4f} | "
            f"{row.gdp_delta_vs_base:,.2f} | {row.score_delta_vs_base:.2f} | {row.expected_effect} |"
        )
    lines.extend(
        [
            "",
            "## Main Takeaways",
            "",
            f"- Baseline M0 reaches average GDP `{base['per_capita_gdp_mean']:,.2f}` and final GDP `{base['final_per_capita_gdp_mean']:,.2f}` without the extra regulation layer.",
            f"- Best score is `{best_score['id']}` / `{best_score['variant']}` with score delta `{best_score['score_delta_vs_base']:.2f}` versus M0.",
            f"- Best average GDP is `{best_gdp['id']}` / `{best_gdp['variant']}` with GDP delta `{best_gdp['gdp_delta_vs_base']:,.2f}` versus M0.",
            "- A positive result here should be interpreted as improved execution-time policy control rather than a fully retrained algorithmic gain.",
            "- If a macro rule lowers GDP but improves Gini or completion, it is still useful evidence of controllable growth-equity-safety trade-offs.",
            "",
            "The macro layer is most useful as an interpretable policy regulator: it exposes explicit countercyclical, fiscal sustainability, redistribution, and resource-feasibility mechanisms that can be ablated independently.",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate macro regulation layers on top of the grouped Stackelberg policy.")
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
    rows: list[dict] = []
    for spec in variant_specs():
        for seed in args.eval_seeds:
            print(f"running {spec['id']} {spec['variant']} seed={seed}", flush=True)
            rows.append(run_one(spec, args, seed))

    episode_df = pd.DataFrame(rows)
    summary = aggregate(rows)
    episode_path = RESULTS_DIR / "macro_regulation_ablation_episode_results.csv"
    summary_path = RESULTS_DIR / "macro_regulation_ablation_summary.csv"
    episode_df.to_csv(episode_path, index=False)
    summary.to_csv(summary_path, index=False)
    figure_path = make_figure(summary)
    report_path = write_report(summary, figure_path, args)

    print(f"wrote {episode_path.relative_to(ROOT)}")
    print(f"wrote {summary_path.relative_to(ROOT)}")
    print(f"wrote {figure_path.relative_to(ROOT)}")
    print(f"wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
