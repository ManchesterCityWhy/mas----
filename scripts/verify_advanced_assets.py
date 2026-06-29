from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def fail(message: str) -> None:
    print(f"FAIL {message}")
    raise SystemExit(1)


def ok(message: str) -> None:
    print(f"OK {message}")


def require_file(path: str, min_size: int = 1) -> Path:
    full = ROOT / path
    if not full.exists():
        fail(f"missing {path}")
    if full.stat().st_size < min_size:
        fail(f"too small {path}: {full.stat().st_size} bytes")
    ok(path)
    return full


def read_single_row(path: str) -> dict[str, str]:
    full = require_file(path)
    with full.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        fail(f"{path} should contain exactly one summary row, found {len(rows)}")
    return rows[0]


def as_float(row: dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except Exception as exc:
        fail(f"invalid numeric value for {key}: {row.get(key)!r} ({exc})")


def as_bool(row: dict[str, str], key: str) -> bool:
    return row.get(key, "").strip().lower() == "true"


def main() -> None:
    require_file("COURSEWORK_STATUS.md", min_size=1000)
    require_file("BASELINE_REPRODUCTION.md", min_size=1000)
    transcript = require_file("demo/advanced_demo_walkthrough_transcript.txt", min_size=1000)
    transcript_text = transcript.read_text(encoding="utf-8")
    for marker in ["VERIFY_BASELINE_REPRODUCTION_PASSED", "VERIFY_ADVANCED_ASSETS_PASSED"]:
        if marker not in transcript_text:
            fail(f"demo transcript missing {marker}")
    require_file("external/TaxAI/cfg/fast.yaml", min_size=500)
    require_file("stackelberg/grouped_stackelberg.py", min_size=100)
    require_file("results/baseline_reproduction_metrics.csv", min_size=500)
    require_file("results/baseline_vs_innovation_metrics.csv", min_size=500)
    mappo = read_single_row("results/harl_mappo_model_metrics.csv")
    if int(float(mappo.get("years", "0"))) < 300:
        fail("MAPPO evaluation is shorter than 300 years")
    if as_float(mappo, "per_capita_gdp") < 2_000_000:
        fail("MAPPO per_capita_gdp is below expected reproduction threshold")
    require_file("results/harl_mappo_model_training_curves.csv", min_size=500)
    n100_mappo = read_single_row("results/harl_mappo_model_metrics_n100_social_welfare.csv")
    if int(float(n100_mappo.get("years", "0"))) < 300:
        fail("N=100 MAPPO evaluation is shorter than 300 years")
    require_file("results/harl_mappo_model_training_curves_n100_social_welfare.csv", min_size=500)
    require_file("results/maddpg_metrics_n100_gdp.csv", min_size=500)
    require_file("results/maddpg_step_metrics_n100_gdp.csv", min_size=200)
    require_file("results/maddpg_group_metrics_n100_gdp.csv", min_size=500)
    stable_maddpg = read_single_row("results/maddpg_metrics_n100_gdp_stabilized.csv")
    if as_float(stable_maddpg, "years") < 250:
        fail("stabilized N=100 MADDPG evaluation is shorter than expected")
    require_file("results/maddpg_step_metrics_n100_gdp_stabilized.csv", min_size=1000)
    require_file("results/maddpg_group_metrics_n100_gdp_stabilized.csv", min_size=1000)
    require_file("results/n100_reproduction_metrics.csv", min_size=300)
    require_file("results/ablation_experiment_plan.csv", min_size=1000)
    ablation_summary = require_file("results/stackelberg_ablation_summary.csv", min_size=1000)
    require_file("results/stackelberg_ablation_episode_results.csv", min_size=1000)
    macro_summary = require_file("results/macro_regulation_ablation_summary.csv", min_size=1000)
    require_file("results/macro_regulation_ablation_episode_results.csv", min_size=1000)
    trick_summary = require_file("results/execution_trick_sweep_summary.csv", min_size=1000)
    require_file("results/execution_trick_sweep_episode_results.csv", min_size=1000)
    simplification_summary = require_file("results/policy_simplification_sweep_summary.csv", min_size=1000)
    require_file("results/policy_simplification_sweep_episode_results.csv", min_size=1000)
    late_tax_grid_summary = require_file("results/late_tax_grid_sweep_summary.csv", min_size=1000)
    require_file("results/late_tax_grid_sweep_episode_results.csv", min_size=1000)
    late_tax_robustness_summary = require_file("results/late_tax_robustness_eval_summary.csv", min_size=1000)
    require_file("results/late_tax_robustness_eval_episode_results.csv", min_size=1000)
    require_file("results/cem_continuation_eval_summary.csv", min_size=200)
    require_file("results/cem_continuation_eval_episode_results.csv", min_size=200)
    require_file("results/paper_reproduction_gap_matrix.csv", min_size=1000)
    require_file("report/figures/baseline_vs_innovation.png", min_size=1000)
    require_file("report/figures/final_policy_effects.png", min_size=1000)
    require_file("report/figures/training_curve_comparison.png", min_size=1000)
    require_file("report/figures/harl_mappo_model_training_curves.png", min_size=1000)
    require_file("report/figures/harl_mappo_model_training_curves_n100_social_welfare.png", min_size=1000)
    require_file("report/figures/n100_mappo_maddpg_final_effects.png", min_size=1000)
    require_file("report/figures/stackelberg_ablation_results.png", min_size=1000)
    require_file("report/figures/macro_regulation_ablation_results.png", min_size=1000)
    require_file("report/figures/late_tax_grid_sweep_results.png", min_size=1000)
    require_file("report/ablation_experiment_design.md", min_size=1000)
    require_file("report/stackelberg_ablation_results.md", min_size=1000)
    require_file("report/macro_regulation_ablation_results.md", min_size=1000)
    require_file("report/execution_trick_sweep_results.md", min_size=1000)
    require_file("report/policy_simplification_sweep_results.md", min_size=1000)
    require_file("report/late_tax_grid_sweep_results.md", min_size=1000)
    require_file("report/late_tax_robustness_eval_results.md", min_size=1000)
    require_file("report/cem_continuation_eval_results.md", min_size=500)
    require_file("report/paper_reproduction_gap_analysis.md", min_size=1000)
    require_file("report/n100_reproduction_results.md", min_size=1000)
    require_file("report/advanced_stackelberg_report_source.md", min_size=3000)
    require_file("report/taxai_optimal_tax_report.tex", min_size=3000)
    require_file("report/taxai_optimal_tax_report.bib", min_size=500)
    for style in ["icml2022.sty", "icml2022.bst", "fancyhdr.sty", "algorithm.sty", "algorithmic.sty"]:
        require_file(f"report/{style}", min_size=1000)
    require_file("report/figures/advanced_stackelberg_summary.png", min_size=1000)
    require_file("report/figures/stackelberg_gdp_gini_trajectory.png", min_size=1000)
    require_file("report/figures/stackelberg_cem_training_frontier.png", min_size=1000)
    require_file("report/figures/stackelberg_group_outcomes.png", min_size=1000)
    require_file("output/advanced_stackelberg_report.pdf", min_size=1000)
    require_file("models/harl_mappo_taxai/run_quick/actor_agent0.pt", min_size=1000)
    require_file("models/harl_mappo_taxai/run_quick/critic_agent.pt", min_size=1000)
    require_file("models/harl_mappo_taxai/run_n100_social_welfare/actor_agent0.pt", min_size=1000)
    require_file("models/harl_mappo_taxai/run_n100_social_welfare/critic_agent.pt", min_size=1000)
    require_file("models/maddpg_taxai/run_n100_gdp/agent_0.pt", min_size=1000)
    require_file("models/maddpg_taxai/run_n100_gdp/agent_3.pt", min_size=1000)
    require_file("stackelberg/models/grouped_stackelberg_cem300_10000/best_policy.json", min_size=500)
    require_file("stackelberg/models/deep_rl_stackelberg_10000/final_deep_rl_policy.pt", min_size=1000)

    cem = read_single_row("stackelberg/results/cem/grouped_stackelberg_metrics_cem300_10000.csv")
    if int(float(cem.get("n_households", "0"))) != 10000:
        fail("CEM n_households is not 10000")
    if int(float(cem.get("years", "0"))) < 300:
        fail("CEM run is shorter than 300 years")
    if as_float(cem, "per_capita_gdp") < 10_000_000:
        fail("CEM per_capita_gdp is below 1e7")
    for key in ["completed", "gdp_target_met", "final_gdp_target_met", "welfare_target_met"]:
        if not as_bool(cem, key):
            fail(f"CEM {key} is not true")
    ok("CEM 10000-household 300-year targets")

    deep = read_single_row("stackelberg/results/deep_rl/deep_rl_stackelberg_metrics_10000.csv")
    if int(float(deep.get("n_households", "0"))) != 10000:
        fail("deep RL n_households is not 10000")
    if int(float(deep.get("years", "0"))) < 100:
        fail("deep RL run is shorter than 100 years")
    if deep.get("alpha") != "1.0":
        fail("deep RL final evaluation is not marked alpha=1.0")
    for key in ["completed", "welfare_target_met", "years_target_met"]:
        if not as_bool(deep, key):
            fail(f"deep RL {key} is not true")
    ok("deep RL 10000-household stability and deep-only evaluation")

    with ablation_summary.open(newline="", encoding="utf-8") as f:
        ablations = {row["id"]: row for row in csv.DictReader(f)}
    for key in ["S0", "S2", "S4", "S5"]:
        if key not in ablations:
            fail(f"ablation summary missing {key}")
    if as_float(ablations["S0"], "years_mean") < 300:
        fail("full Stackelberg ablation reference did not complete")
    if as_float(ablations["S4"], "years_mean") >= 300:
        fail("government-feedback ablation unexpectedly completed")
    if as_float(ablations["S5"], "final_gdp_delta_vs_full") > -1_000_000:
        fail("seed-policy ablation does not show a meaningful final-GDP gap")
    ok("Stackelberg component ablations")

    with macro_summary.open(newline="", encoding="utf-8") as f:
        macro_rows = {row["id"]: row for row in csv.DictReader(f)}
    for key in ["M0", "M1", "M2", "M3", "M4", "M5"]:
        if key not in macro_rows:
            fail(f"macro regulation summary missing {key}")
    if as_float(macro_rows["M0"], "years_mean") < 300:
        fail("macro baseline did not complete")
    if as_float(macro_rows["M0"], "completed_rate") < 1.0:
        fail("macro baseline completion rate is below 1")
    ok("macro regulation ablations")

    with trick_summary.open(newline="", encoding="utf-8") as f:
        trick_rows = {row["id"]: row for row in csv.DictReader(f)}
    for key in ["T0", "T1", "T4", "T6"]:
        if key not in trick_rows:
            fail(f"execution trick sweep missing {key}")
    if as_float(trick_rows["T0"], "years_mean") < 300:
        fail("execution trick baseline did not complete")
    ok("execution trick sweep")

    with simplification_summary.open(newline="", encoding="utf-8") as f:
        simplification_rows = {row["id"]: row for row in csv.DictReader(f)}
    for key in ["P0", "P1", "P5", "P7"]:
        if key not in simplification_rows:
            fail(f"policy simplification sweep missing {key}")
    if as_float(simplification_rows["P0"], "years_mean") < 300:
        fail("policy simplification baseline did not complete")
    ok("policy simplification sweep")

    with late_tax_grid_summary.open(newline="", encoding="utf-8") as f:
        late_tax_grid_rows = {row["id"]: row for row in csv.DictReader(f)}
    for key in ["L0", "L1", "L14", "L16"]:
        if key not in late_tax_grid_rows:
            fail(f"late-tax grid sweep missing {key}")
    if as_float(late_tax_grid_rows["L0"], "years_mean") < 300:
        fail("late-tax grid baseline did not complete")
    ok("late-tax grid sweep")

    with late_tax_robustness_summary.open(newline="", encoding="utf-8") as f:
        late_tax_robustness_rows = {row["id"]: row for row in csv.DictReader(f)}
    for key in ["L0", "L1", "L14", "L16"]:
        if key not in late_tax_robustness_rows:
            fail(f"late-tax robustness evaluation missing {key}")
    if as_float(late_tax_robustness_rows["L0"], "seed_count") < 7:
        fail("late-tax robustness evaluation has fewer than 7 seeds")
    if as_float(late_tax_robustness_rows["L0"], "years_mean") < 300:
        fail("late-tax robustness baseline did not complete")
    ok("late-tax robustness evaluation")

    summary = require_file("results/advanced_stackelberg_metrics.csv", min_size=200)
    with summary.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        fail("advanced_stackelberg_metrics.csv should include CEM and deep RL rows")
    ok("advanced Stackelberg summary table")

    package = require_file("output/advanced_stackelberg_submission.zip", min_size=1000)
    with zipfile.ZipFile(package) as zf:
        bad_member = zf.testzip()
        if bad_member:
            fail(f"advanced package CRC failed for {bad_member}")
        names = set(zf.namelist())
        required = [
            "advanced_stackelberg_submission/COURSEWORK_STATUS.md",
            "advanced_stackelberg_submission/BASELINE_REPRODUCTION.md",
            "advanced_stackelberg_submission/ADVANCED_DEMO_SCRIPT.md",
            "advanced_stackelberg_submission/demo/advanced_demo_walkthrough_transcript.txt",
            "advanced_stackelberg_submission/results/baseline_reproduction_metrics.csv",
            "advanced_stackelberg_submission/results/baseline_vs_innovation_metrics.csv",
            "advanced_stackelberg_submission/results/advanced_stackelberg_metrics.csv",
            "advanced_stackelberg_submission/results/harl_mappo_model_metrics.csv",
            "advanced_stackelberg_submission/results/harl_mappo_model_training_curves.csv",
            "advanced_stackelberg_submission/results/harl_mappo_model_metrics_n100_social_welfare.csv",
            "advanced_stackelberg_submission/results/maddpg_metrics_n100_gdp.csv",
            "advanced_stackelberg_submission/results/maddpg_metrics_n100_gdp_stabilized.csv",
            "advanced_stackelberg_submission/results/n100_reproduction_metrics.csv",
            "advanced_stackelberg_submission/results/ablation_experiment_plan.csv",
            "advanced_stackelberg_submission/results/stackelberg_ablation_summary.csv",
            "advanced_stackelberg_submission/results/stackelberg_ablation_episode_results.csv",
            "advanced_stackelberg_submission/results/macro_regulation_ablation_summary.csv",
            "advanced_stackelberg_submission/results/macro_regulation_ablation_episode_results.csv",
            "advanced_stackelberg_submission/results/execution_trick_sweep_summary.csv",
            "advanced_stackelberg_submission/results/execution_trick_sweep_episode_results.csv",
            "advanced_stackelberg_submission/results/policy_simplification_sweep_summary.csv",
            "advanced_stackelberg_submission/results/policy_simplification_sweep_episode_results.csv",
            "advanced_stackelberg_submission/results/late_tax_grid_sweep_summary.csv",
            "advanced_stackelberg_submission/results/late_tax_grid_sweep_episode_results.csv",
            "advanced_stackelberg_submission/results/late_tax_robustness_eval_summary.csv",
            "advanced_stackelberg_submission/results/late_tax_robustness_eval_episode_results.csv",
            "advanced_stackelberg_submission/results/cem_continuation_eval_summary.csv",
            "advanced_stackelberg_submission/results/cem_continuation_eval_episode_results.csv",
            "advanced_stackelberg_submission/results/paper_reproduction_gap_matrix.csv",
            "advanced_stackelberg_submission/report/advanced_stackelberg_report_source.md",
            "advanced_stackelberg_submission/report/ablation_experiment_design.md",
            "advanced_stackelberg_submission/report/paper_reproduction_gap_analysis.md",
            "advanced_stackelberg_submission/report/taxai_optimal_tax_report.tex",
            "advanced_stackelberg_submission/report/taxai_optimal_tax_report.bib",
            "advanced_stackelberg_submission/report/icml2022.sty",
            "advanced_stackelberg_submission/report/figures/baseline_vs_innovation.png",
            "advanced_stackelberg_submission/report/figures/final_policy_effects.png",
            "advanced_stackelberg_submission/report/figures/training_curve_comparison.png",
            "advanced_stackelberg_submission/report/figures/harl_mappo_model_training_curves.png",
            "advanced_stackelberg_submission/report/figures/harl_mappo_model_training_curves_n100_social_welfare.png",
            "advanced_stackelberg_submission/report/figures/n100_mappo_maddpg_final_effects.png",
            "advanced_stackelberg_submission/report/figures/stackelberg_ablation_results.png",
            "advanced_stackelberg_submission/report/figures/macro_regulation_ablation_results.png",
            "advanced_stackelberg_submission/report/figures/late_tax_grid_sweep_results.png",
            "advanced_stackelberg_submission/report/n100_reproduction_results.md",
            "advanced_stackelberg_submission/report/stackelberg_ablation_results.md",
            "advanced_stackelberg_submission/report/macro_regulation_ablation_results.md",
            "advanced_stackelberg_submission/report/execution_trick_sweep_results.md",
            "advanced_stackelberg_submission/report/policy_simplification_sweep_results.md",
            "advanced_stackelberg_submission/report/late_tax_grid_sweep_results.md",
            "advanced_stackelberg_submission/report/late_tax_robustness_eval_results.md",
            "advanced_stackelberg_submission/report/cem_continuation_eval_results.md",
            "advanced_stackelberg_submission/output/advanced_stackelberg_report.pdf",
            "advanced_stackelberg_submission/scripts/run_advanced_walkthrough.sh",
            "advanced_stackelberg_submission/scripts/run_harl_mappo_taxai.sh",
            "advanced_stackelberg_submission/models/harl_mappo_taxai/run_quick/actor_agent0.pt",
            "advanced_stackelberg_submission/models/harl_mappo_taxai/run_quick/critic_agent.pt",
            "advanced_stackelberg_submission/models/harl_mappo_taxai/run_n100_social_welfare/actor_agent0.pt",
            "advanced_stackelberg_submission/models/harl_mappo_taxai/run_n100_social_welfare/critic_agent.pt",
            "advanced_stackelberg_submission/models/maddpg_taxai/run_n100_gdp/agent_0.pt",
            "advanced_stackelberg_submission/models/maddpg_taxai/run_n100_gdp/agent_3.pt",
            "advanced_stackelberg_submission/stackelberg/results/cem/grouped_stackelberg_metrics_cem300_10000.csv",
            "advanced_stackelberg_submission/stackelberg/results/deep_rl/deep_rl_stackelberg_metrics_10000.csv",
            "advanced_stackelberg_submission/stackelberg/models/grouped_stackelberg_cem300_10000/best_policy.json",
            "advanced_stackelberg_submission/stackelberg/models/deep_rl_stackelberg_10000/final_deep_rl_policy.pt",
        ]
    for name in required:
        if name not in names:
            fail(f"advanced package missing {name}")
    ok("advanced submission package")
    print("VERIFY_ADVANCED_ASSETS_PASSED")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"FAIL unexpected error: {exc}")
        sys.exit(1)
