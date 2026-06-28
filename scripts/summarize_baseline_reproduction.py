from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

BASELINE_ROWS = [
    {
        "method": "Heuristic low_tax_growth",
        "env_variant": "original",
        "policy": "low_tax_growth",
        "task": "gdp_gini",
        "n_households": "10",
        "years": "300.0",
        "average_social_welfare": "287.17547174063884",
        "per_capita_gdp": "618323.779991045",
        "income_gini": "0.443274455012664",
        "wealth_gini": "0.4855593658425181",
        "source": "archived results/final_metrics.csv",
    },
    {
        "method": "Enhanced responsive policy",
        "env_variant": "enhanced_obs",
        "policy": "gini_responsive_tax",
        "task": "gdp_gini",
        "n_households": "10",
        "years": "300.0",
        "average_social_welfare": "279.4074367308304",
        "per_capita_gdp": "682596.6858536555",
        "income_gini": "0.4364702008643017",
        "wealth_gini": "0.4568062107342855",
        "source": "archived results/final_metrics.csv",
    },
    {
        "method": "Heuristic balanced_tax",
        "env_variant": "original",
        "policy": "balanced_tax",
        "task": "gdp_gini",
        "n_households": "10",
        "years": "300.0",
        "average_social_welfare": "276.68743418470973",
        "per_capita_gdp": "700790.4024007353",
        "income_gini": "0.4364194546405162",
        "wealth_gini": "0.4546811508899249",
        "source": "archived results/final_metrics.csv",
    },
    {
        "method": "Heuristic redistributive_tax",
        "env_variant": "original",
        "policy": "redistributive_tax",
        "task": "gdp_gini",
        "n_households": "10",
        "years": "300.0",
        "average_social_welfare": "257.54276973468785",
        "per_capita_gdp": "694274.5047338129",
        "income_gini": "0.4302702465692694",
        "wealth_gini": "0.4389489737855512",
        "source": "archived results/final_metrics.csv",
    },
    {
        "method": "Heuristic free_market",
        "env_variant": "original",
        "policy": "free_market",
        "task": "gdp_gini",
        "n_households": "10",
        "years": "22.58333333333333",
        "average_social_welfare": "22.352891430656783",
        "per_capita_gdp": "1287979.2169720184",
        "income_gini": "0.3412833062791125",
        "wealth_gini": "0.4505179188593389",
        "source": "archived results/final_metrics.csv",
    },
    {
        "method": "MADDPG learned policy",
        "env_variant": "original",
        "policy": "maddpg_model",
        "task": "gdp_gini",
        "n_households": "10",
        "years": "293.9166666666667",
        "average_social_welfare": "240.93361292928287",
        "per_capita_gdp": "477570.12142994045",
        "income_gini": "0.5548929380811566",
        "wealth_gini": "0.5321573263817277",
        "source": "archived results/final_metrics.csv",
    },
    {
        "method": "Enhanced-observation MADDPG",
        "env_variant": "enhanced_obs",
        "policy": "enhanced_maddpg_model",
        "task": "gdp_gini",
        "n_households": "10",
        "years": "50.833333333333336",
        "average_social_welfare": "45.39275289040688",
        "per_capita_gdp": "922962.0648143088",
        "income_gini": "0.3877686957489869",
        "wealth_gini": "0.500370058569379",
        "source": "archived results/final_metrics.csv",
    },
    {
        "method": "HARL-HATRPO stable",
        "env_variant": "harl_taxai_stable_wrapper",
        "policy": "harl_hatrpo_model",
        "task": "gdp_gini",
        "n_households": "10",
        "years": "300.0",
        "average_social_welfare": "295.08306965910447",
        "per_capita_gdp": "2505951.702567662",
        "income_gini": "0.4364379805845324",
        "wealth_gini": "0.42203016985613095",
        "source": "archived results/final_metrics.csv",
    },
]

BASELINE_FIELDS = [
    "method",
    "env_variant",
    "policy",
    "task",
    "n_households",
    "years",
    "average_social_welfare",
    "per_capita_gdp",
    "income_gini",
    "wealth_gini",
    "source",
]

COMPARISON_FIELDS = [
    "category",
    "method",
    "policy",
    "n_households",
    "years",
    "per_capita_gdp",
    "final_per_capita_gdp",
    "average_social_welfare",
    "wealth_gini",
    "income_gini",
    "completed",
    "gdp_target_met",
    "welfare_target_met",
    "source",
]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def read_optional_mappo_row() -> dict[str, str] | None:
    path = RESULTS_DIR / "harl_mappo_model_metrics.csv"
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    row = rows[0]
    return {
        "method": row.get("method", "HARL-MAPPO reproduction"),
        "env_variant": row.get("env_variant", "harl_taxai_stable_wrapper"),
        "policy": row.get("policy", "harl_mappo_model"),
        "task": row.get("task", "gdp_gini"),
        "n_households": "10",
        "years": row.get("years", ""),
        "average_social_welfare": row.get("average_social_welfare", ""),
        "per_capita_gdp": row.get("per_capita_gdp", ""),
        "income_gini": row.get("income_gini", ""),
        "wealth_gini": row.get("wealth_gini", ""),
        "source": "results/harl_mappo_model_metrics.csv",
    }


def baseline_rows() -> list[dict[str, str]]:
    rows = list(BASELINE_ROWS)
    mappo = read_optional_mappo_row()
    if mappo is not None:
        rows = [row for row in rows if row["policy"] != "harl_mappo_model"]
        rows.append(mappo)
    return rows


def baseline_comparison_rows() -> list[dict[str, str]]:
    rows = []
    for row in baseline_rows():
        rows.append(
            {
                "category": "baseline",
                "method": row["method"],
                "policy": row["policy"],
                "n_households": row["n_households"],
                "years": row["years"],
                "per_capita_gdp": row["per_capita_gdp"],
                "final_per_capita_gdp": "",
                "average_social_welfare": row["average_social_welfare"],
                "wealth_gini": row["wealth_gini"],
                "income_gini": row["income_gini"],
                "completed": str(float(row["years"]) >= 300.0),
                "gdp_target_met": str(float(row["per_capita_gdp"]) >= 10_000_000.0),
                "welfare_target_met": "not_comparable",
                "source": row["source"],
            }
        )
    return rows


def advanced_comparison_rows() -> list[dict[str, str]]:
    path = RESULTS_DIR / "advanced_stackelberg_metrics.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        advanced = list(csv.DictReader(f))
    rows = []
    for row in advanced:
        rows.append(
            {
                "category": "innovation",
                "method": row["method"],
                "policy": row["policy"],
                "n_households": row["n_households"],
                "years": row["years"],
                "per_capita_gdp": row["per_capita_gdp"],
                "final_per_capita_gdp": row["final_per_capita_gdp"],
                "average_social_welfare": row["average_social_welfare"],
                "wealth_gini": row["wealth_gini"],
                "income_gini": row["income_gini"],
                "completed": row["completed"],
                "gdp_target_met": row["gdp_target_met"],
                "welfare_target_met": row["welfare_target_met"],
                "source": row["source_file"],
            }
        )
    return rows


def main() -> None:
    write_csv(RESULTS_DIR / "baseline_reproduction_metrics.csv", BASELINE_FIELDS, baseline_rows())
    comparison = baseline_comparison_rows() + advanced_comparison_rows()
    write_csv(RESULTS_DIR / "baseline_vs_innovation_metrics.csv", COMPARISON_FIELDS, comparison)


if __name__ == "__main__":
    main()
