from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

SOURCES = [
    ROOT / "stackelberg" / "results" / "cem" / "grouped_stackelberg_metrics_cem300_10000.csv",
    ROOT / "stackelberg" / "results" / "deep_rl" / "deep_rl_stackelberg_metrics_10000.csv",
]

KEEP_COLUMNS = [
    "method",
    "env_variant",
    "policy",
    "n_households",
    "years",
    "completed",
    "per_capita_gdp",
    "final_per_capita_gdp",
    "average_social_welfare",
    "paper_average_social_welfare",
    "mean_household_utility",
    "wealth_gini",
    "income_gini",
    "alpha",
    "gdp_target_met",
    "final_gdp_target_met",
    "welfare_target_met",
    "years_target_met",
    "source_file",
]


def read_first_row(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    row = rows[0]
    row["source_file"] = str(path.relative_to(ROOT))
    return {col: row.get(col, "") for col in KEEP_COLUMNS}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [row for path in SOURCES if (row := read_first_row(path))]
    output = RESULTS_DIR / "advanced_stackelberg_metrics.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=KEEP_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
