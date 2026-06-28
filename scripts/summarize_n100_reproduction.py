from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
REPORT = ROOT / "report"


INPUTS = [
    RESULTS / "harl_mappo_model_metrics_n100_social_welfare.csv",
    RESULTS / "maddpg_metrics_n100_gdp.csv",
    RESULTS / "maddpg_metrics_n100_gdp_stabilized.csv",
]


def load_metrics() -> pd.DataFrame:
    rows = []
    for path in INPUTS:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["source_file"] = path.name
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True, sort=False)
    keep = [
        "method",
        "policy",
        "task",
        "years",
        "per_capita_gdp",
        "average_social_welfare",
        "wealth_gini",
        "income_gini",
        "source_file",
    ]
    return out[[c for c in keep if c in out.columns]]


def make_figure(df: pd.DataFrame) -> Path | None:
    if df.empty:
        return None
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "n100_mappo_maddpg_final_effects.png"
    labels = [f"{row.policy}\n{row.task}" for row in df.itertuples()]
    metrics = [
        ("years", "Completed years"),
        ("per_capita_gdp", "Per-capita GDP"),
        ("wealth_gini", "Wealth Gini"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(10, 3.2))
    for ax, (column, title) in zip(axes, metrics):
        ax.bar(labels, df[column].astype(float), color=["#386cb0", "#fdb462"][: len(df)])
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=20)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("N=100 MAPPO and MADDPG quick reproduction outcomes", y=1.04)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def write_note(df: pd.DataFrame, figure_path: Path | None) -> Path:
    REPORT.mkdir(parents=True, exist_ok=True)
    out = REPORT / "n100_reproduction_results.md"
    lines = [
        "# N=100 MAPPO/MADDPG Reproduction Results",
        "",
        "This note records the N=100 quick reproduction runs added after the small-scale baseline evidence.",
        "The purpose is to satisfy the assignment's algorithm training/evaluation requirement at the largest planned scale for this coursework, not to claim full TaxAI paper-level convergence.",
        "",
        "## Runs",
        "",
        "- MAPPO: `task=social_welfare`, `N=100`, `training_steps=20000`, 300-year evaluation.",
        "- MADDPG raw: `task=gdp`, `N=100`, `training_steps=12000`, deterministic evaluation without economic action constraints.",
        "- MADDPG stabilized: the same saved model evaluated with a conservative economic action safety layer.",
        "",
    ]
    if figure_path is not None:
        lines.append(f"Figure: `{figure_path.relative_to(ROOT)}`")
        lines.append("")
    if not df.empty:
        lines.extend(
            [
                "## Summary",
                "",
                "| policy | task | years | per-capita GDP | welfare | wealth Gini | income Gini |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in df.itertuples(index=False):
            lines.append(
                f"| {row.policy} | {row.task} | {float(row.years):.1f} | "
                f"{float(row.per_capita_gdp):,.2f} | {float(row.average_social_welfare):,.4f} | "
                f"{float(row.wealth_gini):.4f} | {float(row.income_gini):.4f} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "MAPPO completed the 300-year N=100 evaluation and provides the stronger N=100 baseline evidence in this quick run.",
            "The raw MADDPG policy successfully trains and saves N=100 model files, but it terminates immediately during evaluation because the learned first-step actions violate TaxAI's resource feasibility condition.",
            "The stabilized MADDPG evaluation keeps the same neural policy but clips economically dangerous actions: minimum household saving, maximum household labor, minimum tax rates, and maximum government spending. This raises evaluation length from 1.0 year to about 296 years in the current quick run.",
            "This should be framed as a diagnosis and mitigation, not as a fully converged paper-level MADDPG result. A stronger MADDPG result would require training with the safety layer or a terminal-penalty reward, plus a much longer budget closer to the TaxAI paper.",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load_metrics()
    summary_path = RESULTS / "n100_reproduction_metrics.csv"
    df.to_csv(summary_path, index=False)
    figure_path = make_figure(df)
    note_path = write_note(df, figure_path)
    print(f"wrote {summary_path}")
    if figure_path is not None:
        print(f"wrote {figure_path}")
    print(f"wrote {note_path}")


if __name__ == "__main__":
    main()
