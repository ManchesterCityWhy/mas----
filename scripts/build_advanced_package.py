from __future__ import annotations

import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "advanced_stackelberg_submission.zip"
PREFIX = "advanced_stackelberg_submission"

EXACT_FILES = [
    "README.md",
    "COURSEWORK_STATUS.md",
    "BASELINE_REPRODUCTION.md",
    "ADVANCED_DEMO_SCRIPT.md",
    "demo/advanced_demo_walkthrough_transcript.txt",
    "requirements-repro.txt",
    "external/TaxAI/cfg/fast.yaml",
    "results/baseline_reproduction_metrics.csv",
    "results/baseline_vs_innovation_metrics.csv",
    "results/advanced_stackelberg_metrics.csv",
    "results/harl_mappo_model_metrics.csv",
    "results/harl_mappo_model_training_curves.csv",
    "results/harl_mappo_model_metrics_n100_social_welfare.csv",
    "results/harl_mappo_model_training_curves_n100_social_welfare.csv",
    "results/maddpg_metrics_n100_gdp.csv",
    "results/maddpg_step_metrics_n100_gdp.csv",
    "results/maddpg_group_metrics_n100_gdp.csv",
    "results/maddpg_metrics_n100_gdp_stabilized.csv",
    "results/maddpg_step_metrics_n100_gdp_stabilized.csv",
    "results/maddpg_group_metrics_n100_gdp_stabilized.csv",
    "results/n100_reproduction_metrics.csv",
    "results/ablation_experiment_plan.csv",
    "results/stackelberg_ablation_episode_results.csv",
    "results/stackelberg_ablation_summary.csv",
    "results/macro_regulation_ablation_episode_results.csv",
    "results/macro_regulation_ablation_summary.csv",
    "results/execution_trick_sweep_episode_results.csv",
    "results/execution_trick_sweep_summary.csv",
    "results/policy_simplification_sweep_episode_results.csv",
    "results/policy_simplification_sweep_summary.csv",
    "results/late_tax_grid_sweep_episode_results.csv",
    "results/late_tax_grid_sweep_summary.csv",
    "results/late_tax_robustness_eval_episode_results.csv",
    "results/late_tax_robustness_eval_summary.csv",
    "results/cem_continuation_eval_episode_results.csv",
    "results/cem_continuation_eval_summary.csv",
    "results/paper_reproduction_gap_matrix.csv",
    "report/figures/baseline_vs_innovation.png",
    "report/figures/final_policy_effects.png",
    "report/figures/training_curve_comparison.png",
    "report/figures/harl_mappo_model_training_curves.png",
    "report/figures/harl_mappo_model_training_curves_n100_social_welfare.png",
    "report/figures/n100_mappo_maddpg_final_effects.png",
    "report/figures/stackelberg_ablation_results.png",
    "report/figures/macro_regulation_ablation_results.png",
    "report/figures/late_tax_grid_sweep_results.png",
    "report/ablation_experiment_design.md",
    "report/stackelberg_ablation_results.md",
    "report/macro_regulation_ablation_results.md",
    "report/execution_trick_sweep_results.md",
    "report/policy_simplification_sweep_results.md",
    "report/late_tax_grid_sweep_results.md",
    "report/late_tax_robustness_eval_results.md",
    "report/cem_continuation_eval_results.md",
    "report/paper_reproduction_gap_analysis.md",
    "report/n100_reproduction_results.md",
    "report/advanced_stackelberg_report_source.md",
    "report/taxai_optimal_tax_report.tex",
    "report/taxai_optimal_tax_report.bib",
    "report/icml2022.sty",
    "report/icml2022.bst",
    "report/fancyhdr.sty",
    "report/algorithm.sty",
    "report/algorithmic.sty",
    "report/figures/advanced_stackelberg_summary.png",
    "report/figures/stackelberg_gdp_gini_trajectory.png",
    "report/figures/stackelberg_cem_training_frontier.png",
    "report/figures/stackelberg_group_outcomes.png",
    "output/advanced_stackelberg_report.pdf",
    "output/taxai_optimal_tax_report.pdf",
    "stackelberg/models/grouped_stackelberg_cem300_10000/best_policy.json",
    "stackelberg/models/deep_rl_stackelberg_10000/final_deep_rl_policy.pt",
    "stackelberg/models/deep_rl_stackelberg_10000/best_deep_rl_policy.pt",
    "stackelberg/models/deep_rl_stackelberg_10000/run_metadata.json",
    "models/harl_mappo_taxai/run_quick/model_config.json",
    "models/harl_mappo_taxai/run_quick/run_info.json",
    "models/harl_mappo_taxai/run_n100_social_welfare/model_config.json",
    "models/harl_mappo_taxai/run_n100_social_welfare/run_info.json",
    "models/maddpg_taxai/run_n100_gdp/README.txt",
    "models/maddpg_taxai/run_n100_gdp/steps.txt",
    "models/maddpg_taxai/run_n100_gdp/gov_reward.txt",
    "models/maddpg_taxai/run_n100_gdp/house_reward.txt",
]

GLOBS = [
    "models/harl_mappo_taxai/run_quick/*.pt",
    "models/harl_mappo_taxai/run_n100_social_welfare/*.pt",
    "models/maddpg_taxai/run_n100_gdp/*.pt",
    "scripts/*.sh",
    "scripts/*.py",
    "stackelberg/*.py",
    "stackelberg/*.md",
    "stackelberg/results/cem/*.csv",
    "stackelberg/results/deep_rl/*.csv",
    "taxai_ext/*.py",
    "ha_baseline/*.py",
    "ha_baseline/*.md",
]


def add_file(zf: zipfile.ZipFile, path: Path, seen: set[Path]) -> None:
    if not path.exists() or path.is_dir():
        return
    rel = path.relative_to(ROOT)
    if rel in seen:
        return
    seen.add(rel)
    zf.write(path, Path(PREFIX) / rel)


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = OUTPUT.with_suffix(".zip.tmp")
    if tmp_output.exists():
        tmp_output.unlink()
    seen: set[Path] = set()
    with zipfile.ZipFile(tmp_output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in EXACT_FILES:
            add_file(zf, ROOT / rel, seen)
        for pattern in GLOBS:
            for path in sorted(ROOT.glob(pattern)):
                add_file(zf, path, seen)
    tmp_output.replace(OUTPUT)
    print(f"wrote {OUTPUT} ({len(seen)} files)")


if __name__ == "__main__":
    main()
