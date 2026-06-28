from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "ablation_experiment_plan.csv"
DOC = ROOT / "report" / "ablation_experiment_design.md"


ROWS = [
    {
        "id": "A0",
        "group": "reference",
        "variant": "Full grouped mean-field Stackelberg CEM",
        "change": "Use the checked-in CEM policy with grouping, inequality/GDP/resource feedback, bounded CEM, and 300-year evaluation.",
        "command": "python -m stackelberg.grouped_stackelberg --n-households 10000 --iterations 12 --candidates 32 --elites 8 --train-episode-length 300 --eval-episode-length 300",
        "primary_metrics": "years, per_capita_gdp, final_per_capita_gdp, wealth_gini, income_gini, welfare_target_met",
        "hypothesis": "Best stability/GDP trade-off; serves as the reference row.",
    },
    {
        "id": "A1",
        "group": "large-N representation",
        "variant": "Coarser household grouping",
        "change": "Reduce household groups from wealth decile x productivity quintile x liquidity to wealth quintile x productivity tercile.",
        "command": "add CLI flags --wealth-bins 5 --productivity-bins 3 --disable-liquidity-bin, then rerun CEM with the same seeds.",
        "primary_metrics": "GDP loss, Gini drift, runtime, completion years",
        "hypothesis": "Faster but less heterogeneous; may reduce GDP and make group outcomes less fair.",
    },
    {
        "id": "A2",
        "group": "large-N representation",
        "variant": "No grouped mean-field heterogeneity",
        "change": "Use only aggregate household means for follower response; remove group identity, rank, productivity-bin, and liquidity features.",
        "command": "add --ablate-household-groups and rerun CEM/deep RL evaluation.",
        "primary_metrics": "per_capita_gdp, income_gini, wealth_gini, group utility spread",
        "hypothesis": "Tests whether group heterogeneity is necessary; expected to hurt inequality and final GDP.",
    },
    {
        "id": "A3",
        "group": "Stackelberg structure",
        "variant": "Government-only policy search",
        "change": "Freeze household response to the high-saving heuristic and search only government tax/spending parameters.",
        "command": "add --freeze-household-policy heuristic and rerun CEM.",
        "primary_metrics": "GDP, welfare, early termination rate",
        "hypothesis": "Separates leader-policy improvement from adaptive follower response.",
    },
    {
        "id": "A4",
        "group": "policy feedback",
        "variant": "Remove inequality feedback",
        "change": "Set income/wealth tax response-to-Gini parameters to zero during CEM sampling and evaluation.",
        "command": "add --zero-gini-feedback or clamp param_*_gini = 0.",
        "primary_metrics": "wealth_gini, income_gini, GDP",
        "hypothesis": "Should improve or preserve GDP in some runs but weaken distributional control.",
    },
    {
        "id": "A5",
        "group": "policy feedback",
        "variant": "Remove GDP-gap feedback",
        "change": "Set spending, saving, and labor GDP-gap response parameters to zero.",
        "command": "add --zero-gdp-gap-feedback or clamp param_*_gdp_gap = 0.",
        "primary_metrics": "final_per_capita_gdp, completion, tax volatility",
        "hypothesis": "Tests whether dynamic macro feedback drives the high final GDP.",
    },
    {
        "id": "A6",
        "group": "search algorithm",
        "variant": "Random search instead of CEM elite update",
        "change": "Keep the same candidate budget but do not update mean/std from elite policies.",
        "command": "add --disable-cem-update --iterations 12 --candidates 32.",
        "primary_metrics": "best score by iteration, target hit rate",
        "hypothesis": "Expected to show CEM is more sample-efficient than unguided random search.",
    },
    {
        "id": "A7",
        "group": "search algorithm",
        "variant": "No warm-start policy",
        "change": "Start CEM from the broad prior instead of the high-growth warm-start policy.",
        "command": "remove --warm-start-policy from the 300-year CEM command.",
        "primary_metrics": "best score, years, GDP target hit rate",
        "hypothesis": "Quantifies how much of final performance comes from curriculum/warm start.",
    },
    {
        "id": "A8",
        "group": "safety and constraints",
        "variant": "No late/resource pressure constraints",
        "change": "Zero late-stage and resource-pressure parameters for tax/spending/saving/labor.",
        "command": "add --zero-resource-feedback --zero-late-feedback.",
        "primary_metrics": "termination year, final GDP, government spending, consumption pressure",
        "hypothesis": "Expected to increase instability or early termination under long horizons.",
    },
    {
        "id": "A9",
        "group": "deep RL extension",
        "variant": "Deep RL without CEM teacher",
        "change": "Disable behavior cloning and teacher action mixing; train actor-critic from random initialization.",
        "command": "python -m stackelberg.deep_rl_stackelberg --bc-epochs 0 --teacher-prior-coef 0 --teacher-mode none",
        "primary_metrics": "GDP, years, tax volatility, final alpha",
        "hypothesis": "Tests whether CEM teacher is essential for stabilizing deep policy learning.",
    },
]


def write_csv() -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
        writer.writeheader()
        writer.writerows(ROWS)


def write_doc() -> None:
    DOC.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Ablation Experiment Design",
        "",
        "These ablations are designed to strengthen the analysis of the grouped mean-field Stackelberg method. A0 is the checked-in reference; A1-A9 isolate representation, Stackelberg structure, policy feedback, search procedure, safety constraints, and deep-RL teacher effects.",
        "",
        "| ID | Group | Variant | Main Question | Key Metrics |",
        "|---|---|---|---|---|",
    ]
    for row in ROWS:
        lines.append(
            f"| {row['id']} | {row['group']} | {row['variant']} | {row['hypothesis']} | {row['primary_metrics']} |"
        )
    lines.extend(
        [
            "",
            "Recommended reporting protocol:",
            "",
            "1. Keep seeds, horizon, target thresholds, and evaluation metrics fixed against A0.",
            "2. Report both average and final per-capita GDP because some policies grow early but collapse late.",
            "3. Report Wealth/Income Gini and group utility spread to avoid optimizing GDP at the cost of household heterogeneity.",
            "4. For CEM variants, plot best score by iteration and target-hit rate; for deep RL variants, plot evaluation GDP/reward by update.",
            "5. Treat A9 as a stability ablation: if random deep RL fails while CEM-teacher deep RL completes, the teacher is justified even when final GDP is below CEM.",
            "",
            f"Machine-readable plan: `{RESULTS.relative_to(ROOT)}`.",
            "",
        ]
    )
    DOC.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    write_csv()
    write_doc()
    print(f"wrote {RESULTS}")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
