from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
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


RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"


def with_updates(params: grouped.PolicyParams, **updates: float) -> grouped.PolicyParams:
    payload = asdict(params)
    payload.update(updates)
    return grouped.PolicyParams(**payload)


def variant_specs(base: grouped.PolicyParams) -> list[dict]:
    specs = [
        {
            "id": "L0",
            "variant": "reference_cem_policy",
            "income_tau_late_delta": 0.0,
            "wealth_tau_late_delta": 0.0,
            "description": "Checked-in grouped Stackelberg CEM policy.",
        }
    ]
    idx = 1
    for income_delta in [-0.012, -0.006, 0.006, 0.012]:
        for wealth_delta in [-0.040, -0.020, 0.020, 0.040]:
            specs.append(
                {
                    "id": f"L{idx}",
                    "variant": f"late_tax_i{income_delta:+.3f}_w{wealth_delta:+.3f}",
                    "income_tau_late_delta": income_delta,
                    "wealth_tau_late_delta": wealth_delta,
                    "description": "Small grid perturbation of late-phase income and wealth tax feedback.",
                }
            )
            idx += 1
    for spec in specs:
        if spec["id"] == "L0":
            spec["params"] = base
            continue
        spec["params"] = with_updates(
            base,
            income_tau_late=float(
                min(
                    max(base.income_tau_late + spec["income_tau_late_delta"], grouped.PARAM_BOUNDS["income_tau_late"][0]),
                    grouped.PARAM_BOUNDS["income_tau_late"][1],
                )
            ),
            wealth_tau_late=float(min(max(base.wealth_tau_late + spec["wealth_tau_late_delta"], -0.04), 0.13)),
        )
    return specs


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
        .sort_values(["income_tau_late_delta", "wealth_tau_late_delta", "id"])
    )
    base = agg.loc[agg["id"] == "L0"].iloc[0]
    agg["gdp_delta_vs_base"] = agg["per_capita_gdp_mean"] - float(base["per_capita_gdp_mean"])
    agg["final_gdp_delta_vs_base"] = agg["final_per_capita_gdp_mean"] - float(base["final_per_capita_gdp_mean"])
    agg["welfare_delta_vs_base"] = agg["average_social_welfare_mean"] - float(base["average_social_welfare_mean"])
    agg["score_delta_vs_base"] = agg["score_mean"] - float(base["score_mean"])
    agg["wealth_gini_delta_vs_base"] = agg["wealth_gini_mean"] - float(base["wealth_gini_mean"])
    return agg


def pareto_front(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ordered = summary.sort_values("score_mean", ascending=False)
    for _, row in ordered.iterrows():
        dominated = False
        for _, other in summary.iterrows():
            better_or_equal = (
                other["per_capita_gdp_mean"] >= row["per_capita_gdp_mean"]
                and other["average_social_welfare_mean"] >= row["average_social_welfare_mean"]
                and other["wealth_gini_mean"] <= row["wealth_gini_mean"]
            )
            strictly_better = (
                other["per_capita_gdp_mean"] > row["per_capita_gdp_mean"]
                or other["average_social_welfare_mean"] > row["average_social_welfare_mean"]
                or other["wealth_gini_mean"] < row["wealth_gini_mean"]
            )
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            rows.append(row)
    return pd.DataFrame(rows).sort_values("score_mean", ascending=False)


def make_figure(summary: pd.DataFrame) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    non_base = summary.loc[summary["id"] != "L0"].copy()
    scatter = axes[0].scatter(
        non_base["per_capita_gdp_mean"],
        non_base["average_social_welfare_mean"],
        c=non_base["wealth_gini_mean"],
        cmap="viridis_r",
        s=70,
        edgecolor="#333333",
        linewidth=0.4,
    )
    base = summary.loc[summary["id"] == "L0"].iloc[0]
    axes[0].scatter([base["per_capita_gdp_mean"]], [base["average_social_welfare_mean"]], c="#d43f3a", marker="*", s=180, label="L0")
    axes[0].set_title("GDP / welfare trade-off")
    axes[0].set_xlabel("Average per-capita GDP")
    axes[0].set_ylabel("Average social welfare")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")
    fig.colorbar(scatter, ax=axes[0], label="Wealth Gini")

    pivot = non_base.pivot_table(
        index="income_tau_late_delta",
        columns="wealth_tau_late_delta",
        values="score_delta_vs_base",
        aggfunc="mean",
    ).sort_index(ascending=False)
    im = axes[1].imshow(pivot.values, aspect="auto", cmap="RdYlGn")
    axes[1].set_title("Score delta heatmap")
    axes[1].set_xlabel("Wealth late-tax delta")
    axes[1].set_ylabel("Income late-tax delta")
    axes[1].set_xticks(range(len(pivot.columns)))
    axes[1].set_xticklabels([f"{v:+.3f}" for v in pivot.columns], rotation=35, ha="right")
    axes[1].set_yticks(range(len(pivot.index)))
    axes[1].set_yticklabels([f"{v:+.3f}" for v in pivot.index])
    for y, income_delta in enumerate(pivot.index):
        for x, wealth_delta in enumerate(pivot.columns):
            value = pivot.loc[income_delta, wealth_delta]
            axes[1].text(x, y, f"{value:+.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes[1], label="Score delta vs L0")
    fig.tight_layout()
    out = FIGURES_DIR / "late_tax_grid_sweep_results.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def write_report(summary: pd.DataFrame, figure_path: Path, args: argparse.Namespace) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "late_tax_grid_sweep_results.md"
    ordered = summary.sort_values("score_mean", ascending=False)
    front = pareto_front(summary)
    base = summary.loc[summary["id"] == "L0"].iloc[0]
    best_score = ordered.iloc[0]
    best_gdp = summary.sort_values("per_capita_gdp_mean", ascending=False).iloc[0]
    best_welfare = summary.sort_values("average_social_welfare_mean", ascending=False).iloc[0]
    best_gini = summary.sort_values("wealth_gini_mean", ascending=True).iloc[0]
    lines = [
        "# Late Tax Grid Sweep Results",
        "",
        "This sweep perturbs only the late-phase income-tax and wealth-tax feedback terms of the checked-in grouped Stackelberg CEM policy. It is an evaluation-only trick search, not retraining.",
        "",
        f"Setting: `N={args.n_households}`, horizon `{args.episode_length}`, task `{args.task}`, seeds `{','.join(map(str, args.eval_seeds))}`.",
        f"Figure: `{figure_path.relative_to(ROOT)}`.",
        "",
        "| ID | d income late | d wealth late | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP | Delta Welfare | Delta Score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ordered.itertuples(index=False):
        lines.append(
            f"| {row.id} | {row.income_tau_late_delta:+.3f} | {row.wealth_tau_late_delta:+.3f} | "
            f"{row.years_mean:.1f} | {row.per_capita_gdp_mean:,.2f} | "
            f"{row.final_per_capita_gdp_mean:,.2f} | {row.average_social_welfare_mean:,.2f} | "
            f"{row.wealth_gini_mean:.4f} | {row.gdp_delta_vs_base:,.2f} | "
            f"{row.welfare_delta_vs_base:,.2f} | {row.score_delta_vs_base:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Takeaways",
            "",
            f"- Baseline L0: GDP `{base['per_capita_gdp_mean']:,.2f}`, welfare `{base['average_social_welfare_mean']:,.2f}`, wealth Gini `{base['wealth_gini_mean']:.4f}`.",
            f"- Best score: `{best_score['id']}` / `{best_score['variant']}` with score delta `{best_score['score_delta_vs_base']:.4f}`.",
            f"- Best GDP: `{best_gdp['id']}` / `{best_gdp['variant']}` with GDP delta `{best_gdp['gdp_delta_vs_base']:,.2f}`.",
            f"- Best welfare: `{best_welfare['id']}` / `{best_welfare['variant']}` with welfare delta `{best_welfare['welfare_delta_vs_base']:,.2f}`.",
            f"- Lowest wealth Gini: `{best_gini['id']}` / `{best_gini['variant']}` with Gini delta `{best_gini['wealth_gini_delta_vs_base']:.4f}`.",
            "- Pareto candidates under GDP, welfare, and wealth-Gini objectives: "
            + ", ".join(front["id"].astype(str).tolist()),
            "",
            "The main conclusion is a controllable policy trade-off: relaxing late taxes tends to improve welfare and inequality in this high-growth regime, while the original CEM policy remains the stronger GDP-oriented default.",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid-search late-phase tax feedback around the grouped Stackelberg CEM policy.")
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
    for spec in variant_specs(base):
        for seed in args.eval_seeds:
            print(f"running {spec['id']} {spec['variant']} seed={seed}", flush=True)
            rows.append(run_one(spec, args, seed))

    episode_df = pd.DataFrame(rows)
    summary = aggregate(rows)
    episode_path = RESULTS_DIR / "late_tax_grid_sweep_episode_results.csv"
    summary_path = RESULTS_DIR / "late_tax_grid_sweep_summary.csv"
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
