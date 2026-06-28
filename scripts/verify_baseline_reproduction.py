from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def fail(message: str) -> None:
    print(f"FAIL {message}")
    raise SystemExit(1)


def ok(message: str) -> None:
    print(f"OK {message}")


def require(path: str, min_size: int = 1) -> Path:
    full = ROOT / path
    if not full.exists():
        fail(f"missing {path}")
    if full.stat().st_size < min_size:
        fail(f"too small {path}")
    ok(path)
    return full


def csv_rows(path: str) -> list[dict[str, str]]:
    full = require(path)
    with full.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    baseline = csv_rows("results/baseline_reproduction_metrics.csv")
    comparison = csv_rows("results/baseline_vs_innovation_metrics.csv")
    require("report/figures/baseline_vs_innovation.png", min_size=1000)
    require("report/figures/final_policy_effects.png", min_size=1000)
    require("report/figures/training_curve_comparison.png", min_size=1000)
    require("report/figures/harl_mappo_model_training_curves.png", min_size=1000)
    require("results/harl_mappo_model_training_curves.csv", min_size=500)
    require("BASELINE_REPRODUCTION.md", min_size=1000)

    policies = {row["policy"] for row in baseline}
    for required in ["low_tax_growth", "balanced_tax", "maddpg_model", "enhanced_maddpg_model", "harl_hatrpo_model", "harl_mappo_model"]:
        if required not in policies:
            fail(f"baseline policy missing: {required}")
    if len(baseline) < 8:
        fail(f"expected at least 8 baseline rows, got {len(baseline)}")
    categories = {row["category"] for row in comparison}
    if "baseline" not in categories or "innovation" not in categories:
        fail("comparison table must include baseline and innovation categories")
    best_baseline = max(float(row["per_capita_gdp"]) for row in baseline)
    if best_baseline < 2_000_000:
        fail("best baseline GDP is unexpectedly low")
    mappo = next(row for row in baseline if row["policy"] == "harl_mappo_model")
    if float(mappo["years"]) < 300:
        fail("MAPPO did not complete 300 years")
    if float(mappo["per_capita_gdp"]) < 2_000_000:
        fail("MAPPO GDP is unexpectedly low")
    ok("baseline reproduction metrics")
    print("VERIFY_BASELINE_REPRODUCTION_PASSED")


if __name__ == "__main__":
    main()
