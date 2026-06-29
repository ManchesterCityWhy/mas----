# TaxAI optimal tax assignment

This workspace contains the selected topic **optimal tax design** and a reproducible TaxAI workflow.

## Quick commands

Create the local environment once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r requirements-repro.txt
```

Then run:

```bash
./scripts/run_smoke_test.sh
./scripts/run_fast_baselines.sh
./scripts/run_enhanced_maddpg.sh
./scripts/evaluate_all.sh
./scripts/make_figures.sh
./scripts/check_harl_taxai_wrapper.sh
./scripts/run_harl_haa2c_taxai.sh
./scripts/evaluate_harl_haa2c_taxai.sh
./scripts/summarize_harl_haa2c.sh
./scripts/check_harl_mappo_taxai.sh
MAPPO_STEPS=12000 ./scripts/run_harl_mappo_taxai.sh
./scripts/evaluate_harl_mappo_taxai.sh
./scripts/summarize_harl_mappo.sh
./scripts/build_report.sh
./scripts/create_demo_video.sh
./scripts/run_demo_walkthrough.sh
./scripts/make_submission_manifest.sh
./scripts/build_submission_package.sh
./scripts/verify_submission.sh
```

For the advanced large-N Stackelberg line, summarize and verify the checked-in
research assets without retraining:

```bash
python3 scripts/summarize_stackelberg_results.py
python3 scripts/summarize_baseline_reproduction.py
python3 scripts/make_baseline_figures.py
python3 scripts/make_comparison_analysis.py
python3 scripts/make_stackelberg_figures.py
python3 scripts/design_ablation_experiments.py
python3 scripts/run_stackelberg_ablation_study.py
python3 scripts/run_macro_regulation_ablation.py
python3 scripts/run_execution_trick_sweep.py
python3 scripts/run_policy_simplification_sweep.py
python3 scripts/run_late_tax_grid_sweep.py
python3 scripts/run_late_tax_robustness_eval.py
python3 scripts/make_paper_reproduction_gap.py
python3 scripts/build_advanced_report.py
python3 scripts/build_advanced_package.py
python3 scripts/verify_baseline_reproduction.py
python3 scripts/verify_advanced_assets.py
./scripts/run_advanced_walkthrough.sh
PACKAGE_NAME="2400013183+陈誉健" ./scripts/finalize_advanced_submission.sh
```

For the final named submission, inject the real identity fields and rebuild:

```bash
STUDENT_NAME="陈誉健 王恒毅 黄乐天" STUDENT_ID="2400013183" PACKAGE_NAME="2400013183+陈誉健" ./scripts/finalize_submission.sh
EXPECT_FINAL=1 STUDENT_NAME="陈誉健 王恒毅 黄乐天" STUDENT_ID="2400013183" PACKAGE_NAME="2400013183+陈誉健" ./scripts/verify_submission.sh
```

The local Python environment is `.venv`. The original TaxAI repository is under `external/TaxAI`.
`evaluate_all.sh` intentionally fails fast if the original or enhanced MADDPG `.pt` files are missing, so run the training scripts before evaluation on a fresh checkout. When multiple `external/TaxAI/agents/models/maddpg/10/run*` directories exist, it evaluates the latest complete run; set `MADDPG_MODEL_DIR=/path/to/runX` to override.
The report uses the ICML 2022 LaTeX style files vendored under `report/`, so `build_report.sh` does not need a network download.

For paper-aligned MAPPO/MADDPG supplements, use:

```bash
# N=100 MAPPO, default task=social_welfare, quick 20k-step run.
./scripts/run_paper_mappo_n100.sh

# N=100 MADDPG, default task=gdp, quick 12k-step run plus group metrics.
./scripts/run_paper_maddpg_n100.sh
```

These are stronger reproduction entry points, but the checked-in MAPPO/MADDPG
results should still be described as functional/basic reproductions unless the
long N=100 multi-seed runs are actually completed.

## Outputs

- Training models: `external/TaxAI/agents/models/` and `models/`.
- Result CSV files: `results/`.
- Baseline reproduction summary: `results/baseline_reproduction_metrics.csv`; baseline-vs-innovation comparison: `results/baseline_vs_innovation_metrics.csv`.
- MAPPO reproduction: checkpoint under `models/harl_mappo_taxai/run_quick/`, metrics in `results/harl_mappo_model_metrics.csv`, and curve data in `results/harl_mappo_model_training_curves.csv`.
- N=100 MAPPO/MADDPG quick reproduction: `results/n100_reproduction_metrics.csv`, `report/n100_reproduction_results.md`, and `report/figures/n100_mappo_maddpg_final_effects.png`.
- Advanced Stackelberg summary: `results/advanced_stackelberg_metrics.csv`, generated from `stackelberg/results/cem/` and `stackelberg/results/deep_rl/`.
- Advanced Stackelberg draft report: `output/advanced_stackelberg_report.pdf`.
- Advanced Stackelberg report source: `report/advanced_stackelberg_report_source.md`.
- ICML2022 LaTeX report source: `report/taxai_optimal_tax_report.tex`; template files are vendored under `report/` from `/Users/why/Desktop/MAS/icml2022`.
- Advanced Stackelberg zip package: `output/advanced_stackelberg_submission.zip`.
- Advanced Stackelberg figures: `report/figures/advanced_stackelberg_summary.png`, `report/figures/stackelberg_gdp_gini_trajectory.png`, `report/figures/stackelberg_cem_training_frontier.png`, and `report/figures/stackelberg_group_outcomes.png`.
- Baseline comparison figure: `report/figures/baseline_vs_innovation.png`.
- Final policy comparison figure: `report/figures/final_policy_effects.png`; training-curve comparison figure: `report/figures/training_curve_comparison.png`; MAPPO curve: `report/figures/harl_mappo_model_training_curves.png`.
- Ablation plan: `results/ablation_experiment_plan.csv` and `report/ablation_experiment_design.md`.
- Stackelberg/CEM ablation results: `results/stackelberg_ablation_summary.csv`, `results/stackelberg_ablation_episode_results.csv`, `report/stackelberg_ablation_results.md`, and `report/figures/stackelberg_ablation_results.png`.
- Macro regulation ablation results: `results/macro_regulation_ablation_summary.csv`, `results/macro_regulation_ablation_episode_results.csv`, `report/macro_regulation_ablation_results.md`, and `report/figures/macro_regulation_ablation_results.png`.
- Execution trick and policy simplification sweeps: `results/execution_trick_sweep_summary.csv`, `results/policy_simplification_sweep_summary.csv`, `report/execution_trick_sweep_results.md`, and `report/policy_simplification_sweep_results.md`.
- Late-tax trick exploration: `results/late_tax_grid_sweep_summary.csv`, `results/late_tax_robustness_eval_summary.csv`, `report/late_tax_grid_sweep_results.md`, `report/late_tax_robustness_eval_results.md`, and `report/figures/late_tax_grid_sweep_results.png`.
- Paper-level reproduction gap matrix: `results/paper_reproduction_gap_matrix.csv` and `report/paper_reproduction_gap_analysis.md`.
- Advanced demo outline: `ADVANCED_DEMO_SCRIPT.md`; terminal walkthrough: `scripts/run_advanced_walkthrough.sh`.
- Advanced demo transcript: `demo/advanced_demo_walkthrough_transcript.txt`.
- Report figures: `report/figures/`.
- HARL-HATRPO stable baseline: implementation in `ha_baseline/`, checkpoint under `models/harl_haa2c_taxai/run_quick/`, metrics in `results/harl_hatrpo_metrics.csv`, and curve data in `results/harl_hatrpo_training_curves.csv`.
- Report source: `report/taxai_optimal_tax_report.tex`.
- Demo script/video: `demo/demo_recording_script.md`, `demo/demo_recording.mp4`. `scripts/run_demo_walkthrough.sh` is a quick no-retraining terminal walkthrough for recording or checking the demo evidence; its latest transcript is saved as `demo/demo_walkthrough_transcript.txt`.
- Submission package: `output/2400013183+陈誉健.zip`.
- Finalizer: `scripts/finalize_submission.sh` writes the report identity block, rebuilds the report/demo, and creates `output/2400013183+陈誉健.zip`.
- Verifier: `scripts/verify_submission.sh` checks the report PDF, ICML files, results, models, demo video, zip layout, UTF-8 flags, and final identity fields.
- Reproducibility metadata: `requirements-repro.txt`, `results/environment.txt`, `results/taxai_version.txt`, and `results/harl_version.txt`.
- Submission manifest: `submission_manifest.txt` and `results/submission_manifest.txt`, regenerated by `scripts/make_submission_manifest.sh`.

## What is original vs. added

- `external/TaxAI/` is the upstream simulator and algorithms. The added `cfg/fast.yaml` is a CPU quick-run config for this assignment.
- The bundled TaxAI source is based on upstream commit `04e7cb17071d942366eb0cad4fb4ba57d02bf612`; `.git` is excluded from the zip, so the commit is recorded in `results/taxai_version.txt`.
- `external/HARL/` is the upstream HARL source used by the HATRPO stable baseline. It is not modified for the TaxAI wrapper; the commit is recorded in `results/harl_version.txt`.
- `taxai_ext/` contains local extensions: enhanced government observations, fixed-policy evaluation, saved MADDPG evaluation, CSV summaries, and plotting.
- `ha_baseline/` contains the local HARL TaxAI wrapper for HATRPO and MAPPO, runtime HARL integration patch, training/evaluation/summarization entry points, and a short README for these lightweight baselines.
- `scripts/run_paper_mappo_n100.sh` and `scripts/run_paper_maddpg_n100.sh` are paper-aligned N=100 reproduction entry points for extending the current evidence toward the original TaxAI paper settings.
- `stackelberg/` contains the large-N grouped mean-field Stackelberg implementation, saved CEM/deep RL models, method notes, and checked-in result CSVs for the advanced coursework direction.
- `stackelberg/macro_regulator.py` contains an execution-time macro regulation layer with countercyclical, fiscal-sustainability, automatic-stabilizer, and resource-feasibility controls.
- `scripts/` contains reproducible shell entry points for smoke testing, training, evaluation, plotting, and report building.
- `scripts/run_late_tax_grid_sweep.py` and `scripts/run_late_tax_robustness_eval.py` explore targeted late-tax policy tricks around the final CEM policy and document the GDP-welfare-inequality trade-off.

See `COURSEWORK_STATUS.md` for the current task interpretation, completed work,
measured effects, and remaining submission gaps.
