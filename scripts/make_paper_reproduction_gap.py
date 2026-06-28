from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = ROOT / "report"


ROWS = [
    {
        "paper_requirement": "Table 2 social-welfare comparison",
        "paper_setting": "N=100, task=social_welfare, 9 baselines, 300-year evaluation",
        "current_status": "Small-scale baseline table exists; N=100 quick MAPPO/MADDPG runs are now checked in",
        "supplement_added": "scripts/run_paper_mappo_n100.sh and scripts/run_paper_maddpg_n100.sh created N=100 rows",
        "remaining_gap": "Need longer training and at least 3 seeds for paper-level comparability",
        "quick_time_estimate": "Completed locally: MAPPO 20k steps in about 6 min including eval; MADDPG 12k steps in about 1-2 min",
        "paper_level_time_estimate": "Two algorithms, 100k-600k steps and 3 seeds: about 8-24+ hours on this machine",
        "priority": "high",
    },
    {
        "paper_requirement": "Figure 3 training curves",
        "paper_setting": "Curves for multiple tasks and algorithms, N=100",
        "current_status": "Training curves exist for N=10 MAPPO and N=100 MAPPO quick run",
        "supplement_added": "N=100 MAPPO script wrote dedicated curve and figure outputs",
        "remaining_gap": "Need rerun MAPPO/MADDPG on gdp, gini, social_welfare, gdp_gini with common x-axis",
        "quick_time_estimate": "The completed one-task N=100 quick pass took under 10 min total",
        "paper_level_time_estimate": "Four tasks x two algorithms x multiple seeds: about 1-2 days",
        "priority": "high",
    },
    {
        "paper_requirement": "Figure 5 MADDPG microeconomic analysis",
        "paper_setting": "MADDPG, N=100, task=gdp, around 6e5 training steps",
        "current_status": "N=100 MADDPG quick run saved group metrics, but the evaluated policy is unstable and terminates early",
        "supplement_added": "evaluate_maddpg_model.py now writes --group-output for tax/labor/consumption/utility by wealth group",
        "remaining_gap": "Need train MADDPG much longer, closer to 6e5 steps, then plot wealthy/middle/poor behavior",
        "quick_time_estimate": "Completed short 12k-step run in about 1-2 min",
        "paper_level_time_estimate": "6e5-step run: several hours to >1 day, depending CPU thermal throttling",
        "priority": "medium",
    },
    {
        "paper_requirement": "Table 4 scalability",
        "paper_setting": "N=10,100,1000,10000 under task=gdp",
        "current_status": "Project has an advanced N=10000 Stackelberg/CEM result, but MARL baselines are not fully scaled",
        "supplement_added": "Scripts expose N as an environment variable and N=100 quick runs were completed",
        "remaining_gap": "MAPPO/MADDPG at N=1000/10000 need substantial optimization or mean-field approximation; coursework scope stops at N=100",
        "quick_time_estimate": "N=100 quick pass completed under 10 min total",
        "paper_level_time_estimate": "N=1000/10000 MARL baselines may be impractical on current CPU-only setup",
        "priority": "low",
    },
    {
        "paper_requirement": "Reproducibility package",
        "paper_setting": "Commands, saved models, metrics, figures, and analysis notes",
        "current_status": "Submission package already contains core code/results/report/model artifacts",
        "supplement_added": "This gap matrix, N=100 summary, and paper-aligned commands document exactly what was reproduced and what remains",
        "remaining_gap": "Package should be rebuilt after any further long-budget run",
        "quick_time_estimate": "5-10 min",
        "paper_level_time_estimate": "Depends on selected training runs",
        "priority": "high",
    },
]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / "paper_reproduction_gap_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ROWS[0]))
        writer.writeheader()
        writer.writerows(ROWS)

    md_path = REPORT / "paper_reproduction_gap_analysis.md"
    lines = [
        "# TaxAI Paper-Level Reproduction Gap Analysis",
        "",
        "This note separates the coursework-level functional reproduction from a full TaxAI paper-level reproduction.",
        "The current project has working MAPPO/MADDPG-style baselines, saved models, evaluation metrics, training curves, and an advanced Stackelberg/CEM extension. It should not be described as a full reproduction of every TaxAI paper experiment.",
        "",
        "## Added Commands",
        "",
        "```bash",
        "# N=100 MAPPO, default task=social_welfare, quick 20k-step run",
        "./scripts/run_paper_mappo_n100.sh",
        "",
        "# N=100 MADDPG, default task=gdp, quick 12k-step run with group metrics",
        "./scripts/run_paper_maddpg_n100.sh",
        "```",
        "",
        "To make the runs closer to the paper, increase `MAPPO_STEPS`, `MADDPG_EPOCHS`, and `MADDPG_EPOCH_LENGTH`, and rerun multiple seeds/tasks.",
        "",
        "## Gap Matrix",
        "",
        "| Requirement | Current status | Supplement | Remaining gap | Time estimate |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in ROWS:
        lines.append(
            "| {paper_requirement} | {current_status} | {supplement_added} | {remaining_gap} | quick: {quick_time_estimate}; paper-level: {paper_level_time_estimate} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Recommended Submission Wording",
            "",
            "A careful claim is: this project reproduces the basic MAPPO and MADDPG training/evaluation workflow in TaxAI and adds an advanced large-population Stackelberg/CEM method. The MAPPO/MADDPG experiments are functional reproductions, not complete paper-level replications, because the original paper also reports N=100, multiple tasks, multiple seeds, long training curves, MADDPG micro-behavior analysis, and scalability experiments.",
            "",
        "The N=100 quick supplement has now been run: MAPPO completes the 300-year evaluation, while the short MADDPG run saves models and group metrics but remains unstable. A full paper-level reproduction is much larger and should be framed as future work unless all long runs are actually completed.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
