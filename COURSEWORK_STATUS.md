# TaxAI Coursework Status

## Task requirements

The selected topic is optimal tax design in TaxAI. The coursework PDF requires:

- A research report in PDF form, preferably at least 3 pages, covering the research plan, training process and parameters, core code, experimental analysis, interesting observations, and references.
- Complete code and saved trained policy networks, with enough explanation for reproduction.
- A recorded demo showing how to start the algorithm and inspect final results.

For the TaxAI topic specifically, the work should exercise a full multi-agent RL training, evaluation, and analysis workflow. The assignment allows direct use of MAPPO/MADDPG, HARL integration, another MARL codebase, or a custom framework. The innovation section explicitly encourages work on large-scale household handling and the heterogeneous government-household Stackelberg structure.

## Current method

This repository currently contains two complementary lines of work:

- Course baseline line: TaxAI fixed-policy evaluation, original MADDPG, enhanced-observation MADDPG, and HARL-HATRPO/MAPPO wrappers under `ha_baseline/`.
- Advanced research line: a large-N grouped mean-field Stackelberg approach under `stackelberg/`, including CEM policy search and a CEM-initialized deep RL actor-critic.

The advanced Stackelberg method compresses 10,000 households into grouped mean-field summaries, lets the government act as a major/leader policy over aggregate statistics, and lets households act as minor/follower policies conditioned on wealth, productivity, liquidity, and group identity.

An additional macro-regulation layer now evaluates execution-time policy control on top of the grouped Stackelberg policy. It exposes countercyclical fiscal adjustment, debt/GDP sustainability control, automatic stabilizers, and a resource-feasibility shield as interpretable mechanisms.

## Completed work and effect

The strongest completed result is the CEM grouped Stackelberg run:

- `n_households`: 10000
- `years`: 300
- `per_capita_gdp`: 23745563.9202
- `final_per_capita_gdp`: 25137932.9885
- `mean_household_utility`: 13.1575
- `wealth_gini`: 0.4941
- `income_gini`: 0.5159
- `gdp_target_met`: True
- `final_gdp_target_met`: True
- `welfare_target_met`: True

The deep RL Stackelberg line is stable but not yet at the same performance level:

- `n_households`: 10000
- `years`: 100
- `per_capita_gdp`: 8142086.2650
- `final_per_capita_gdp`: 4939080.3378
- `paper_average_social_welfare`: 143336.8835
- `wealth_gini`: 0.5059
- `income_gini`: 0.5037
- `alpha`: 1.0, meaning final evaluation uses the deep policy directly
- `gdp_target_met`: False
- `welfare_target_met`: True
- `years_target_met`: True

This means the current repository already has a credible answer to the assignment's large-N and Stackelberg innovation prompt. The CEM version is the result to emphasize in the report. The deep RL version should be framed as an attempted extension: stable and deep-only at evaluation, but still below the stricter GDP target.

The macro-regulation ablation adds a further analysis layer over the CEM policy:

- Setting: `n_households=10000`, `years=300`, seeds `29,31,37`.
- After correcting the patch target and resetting seeds fairly, no external
  macro-regulation variant clearly dominates the original CEM policy on the
  combined score.
- Debt-sustainability and automatic-stabilizer rules can slightly raise GDP
  (`+197,670.63` and `+117,061.74` average per-capita GDP respectively), but
  they reduce welfare and/or worsen inequality in the current setting.
- The resource-feasibility shield remains useful as an interpretable safety
  mechanism for explaining MADDPG's failure mode, but it does not improve the
  already stable CEM policy here.

Additional trick exploration now includes execution-time rules, parameter
simplification, and a targeted late-tax grid:

- Execution-time resource shields, tax relief, and labor boosts do not produce
  a reliable GDP improvement after fair per-rollout seed resetting.
- Small late-tax simplifications improve welfare and inequality but lower GDP,
  making them useful as policy-analysis variants rather than a replacement for
  the main CEM result.
- The late-tax grid and seven-seed robustness check identify a stable
  GDP-welfare-inequality trade-off. `L14` (`income_tau_late +0.012`,
  `wealth_tau_late -0.020`) gives the best robust combined score but only by
  `+0.0023`; `L16` raises average per-capita GDP by about `+151,997` while
  lowering welfare and worsening Gini; `L1` raises welfare by about
  `+1,831,880` and lowers wealth Gini by about `-0.0348` while sacrificing GDP.
  This is strong evidence of controllable policy trade-offs, not a universal
  domination of the checked-in CEM policy.

The baseline reproduction evidence is now summarized separately in `BASELINE_REPRODUCTION.md`. The strongest archived baseline row is `HARL-HATRPO stable`, with 10 households, 300 completed years, per-capita GDP 2,505,951.70, wealth Gini 0.4220, and income Gini 0.4364.

The MAPPO reproduction has also been completed in the same stable TaxAI-HARL
wrapper:

- `algorithm`: MAPPO
- `n_households`: 10
- `training_steps`: 12000
- `evaluation_years`: 300
- `per_capita_gdp`: 2574371.2996
- `average_social_welfare`: 294.4046
- `wealth_gini`: 0.4411
- `income_gini`: 0.4525

An additional N=100 quick reproduction pass has now been completed:

- MAPPO, `task=social_welfare`, `n_households=100`, `training_steps=20000`,
  `evaluation_years=300`, `per_capita_gdp=1,782,429.19`,
  `average_social_welfare=293.8328`, `wealth_gini=0.4940`,
  `income_gini=0.5124`.
- MADDPG, `task=gdp`, `n_households=100`, `training_steps=12000`, saved model
  files and group-level metrics are present. The quick run evaluates to only
  `years=1.0`, so it should be reported as an undertrained/unstable N=100
  reproduction rather than a competitive final policy.
- The MADDPG failure mode has been diagnosed: the raw policy outputs nearly
  minimum tax rates, maximum government spending, low saving, and high labor in
  the first step. This violates TaxAI's resource feasibility condition
  `consumption + government spending <= GDP`, causing immediate termination.
  A stabilized evaluation layer that clips economically dangerous actions raises
  the N=100 MADDPG evaluation to `years=296.17`, `per_capita_gdp=1,932,260.90`,
  `average_social_welfare=285.79`, `wealth_gini=0.4526`, and
  `income_gini=0.6478`.

## Gaps before final submission

- The coursework submission chain is now usable through the advanced package path: `scripts/build_advanced_report.py`, `scripts/build_advanced_package.py`, and `scripts/verify_advanced_assets.py`.
- The remaining MAPPO/MADDPG limitation is paper budget: N=100 quick runs are now checked in, while the TaxAI paper also reports more algorithms, more tasks, longer training, multiple seeds, MADDPG micro-behavior under a much longer GDP run, and scalability experiments.
- New paper-aligned N=100 entry points are available in `scripts/run_paper_mappo_n100.sh` and `scripts/run_paper_maddpg_n100.sh`; they can be rerun with larger step budgets if more time is available.
- The final demo video is still not regenerated here. A recording outline exists at `ADVANCED_DEMO_SCRIPT.md`, and `scripts/run_advanced_walkthrough.sh` provides a terminal walkthrough.

## Work completed in this cleanup pass

- Added `external/TaxAI/cfg/fast.yaml` so the documented quick TaxAI commands using `--config fast` have a concrete CPU-friendly configuration.
- Added `stackelberg/grouped_stackelberg.py` as a compatibility entry point for both documented commands and deep RL imports.
- Added `scripts/summarize_stackelberg_results.py` to collect the current CEM and deep RL Stackelberg summaries into `results/advanced_stackelberg_metrics.csv`.
- Added `scripts/summarize_baseline_reproduction.py`, `scripts/make_baseline_figures.py`, and `scripts/verify_baseline_reproduction.py` to preserve Stage 1 baseline reproduction evidence and compare it with the innovation results.
- Added `scripts/make_stackelberg_figures.py` to generate low-dependency report figures for the advanced result, including summary, trajectory, CEM frontier, and household group outcome views.
- Added `scripts/build_advanced_report.py` to create `output/advanced_stackelberg_report.pdf` as a compact report draft.
- Added `scripts/build_advanced_package.py` to create `output/advanced_stackelberg_submission.zip` with the advanced report, figures, result CSVs, model files, and relevant code.
- Added `scripts/verify_advanced_assets.py` to check the advanced result files, models, figures, summary table, and draft report.
- Added `scripts/run_advanced_walkthrough.sh` and `ADVANCED_DEMO_SCRIPT.md` to support demo recording for the advanced evidence chain.
- Added `ha_baseline/harl_mappo.py` and MAPPO scripts to reproduce a HARL-MAPPO baseline under the same TaxAI wrapper, with checkpoint, metrics, and training curve outputs.
- Added `scripts/make_comparison_analysis.py` to generate final policy effects and training-curve comparison figures.
- Added `scripts/design_ablation_experiments.py` to produce a concrete ablation experiment matrix for grouping, Stackelberg structure, feedback terms, CEM search, safety constraints, and deep-RL teacher effects.
- Added `scripts/run_paper_mappo_n100.sh`, `scripts/run_paper_maddpg_n100.sh`, and `scripts/make_paper_reproduction_gap.py` to document and extend the MAPPO/MADDPG reproduction toward the original TaxAI paper settings.
- Verified the MAPPO wrapper shape at `N=100`: 101 agents, local observation shape `(101, 9)`, shared observation shape `(101, 207)`, and valid first-step GDP/Gini/reward outputs.
- Completed N=100 quick runs and summarized them in `results/n100_reproduction_metrics.csv`, `report/n100_reproduction_results.md`, and `report/figures/n100_mappo_maddpg_final_effects.png`.
- Added and ran Stackelberg/CEM component ablations in `scripts/run_stackelberg_ablation_study.py`. The real ablation outputs are `results/stackelberg_ablation_summary.csv`, `results/stackelberg_ablation_episode_results.csv`, `report/stackelberg_ablation_results.md`, and `report/figures/stackelberg_ablation_results.png`.
- The ablation study supports three main claims: CEM elite search strongly improves final GDP over the seed policy; government adaptive feedback is necessary for long-horizon completion; late-phase feedback is important for final GDP. Resource feedback and household heterogeneity show trade-offs rather than one-way gains, which should be reported honestly.
- Added `stackelberg/macro_regulator.py` and `scripts/run_macro_regulation_ablation.py` to evaluate explicit macro-control mechanisms on top of the final CEM policy.
- Ran the macro-regulation ablation and wrote `results/macro_regulation_ablation_summary.csv`, `results/macro_regulation_ablation_episode_results.csv`, `report/macro_regulation_ablation_results.md`, and `report/figures/macro_regulation_ablation_results.png`.
- Added `scripts/run_execution_trick_sweep.py` and `scripts/run_policy_simplification_sweep.py` to explore extra execution-time and parameter-simplification tricks.
- The execution-trick sweep shows that extra post-hoc action rules do not
  reliably improve GDP after fair seed resetting; growth tax relief slightly
  improves score/welfare/Gini but not GDP.
- The policy-simplification sweep shows that small late-tax simplifications can
  improve welfare and inequality with a tiny score gain, but they lower GDP.
  This is useful analysis, not a replacement for the main CEM policy.
- Added `scripts/run_late_tax_grid_sweep.py` and
  `scripts/run_late_tax_robustness_eval.py` to explore the most active
  late-phase taxation parameters around the final CEM policy. Outputs are
  `results/late_tax_grid_sweep_summary.csv`,
  `results/late_tax_grid_sweep_episode_results.csv`,
  `results/late_tax_robustness_eval_summary.csv`,
  `results/late_tax_robustness_eval_episode_results.csv`,
  `report/late_tax_grid_sweep_results.md`,
  `report/late_tax_robustness_eval_results.md`, and
  `report/figures/late_tax_grid_sweep_results.png`.
- The late-tax robustness check confirms that the best trick is a policy
  trade-off: L14 has a tiny combined-score gain, L16 is the GDP-oriented
  variant, and L1 is the welfare/fairness-oriented variant.
- A small CEM continuation run found a promising high-GDP single-evaluation
  summary, but its saved parameter vector matched the base policy. This exposed
  a reproducibility issue in the continuation output path/random-state handling;
  it should be fixed before claiming a new best policy.

## Recommended next work

- If time is short, submit the current advanced package and frame MAPPO/MADDPG as N=100 quick reproductions plus explicit paper-budget gap analysis.
- If more compute time is available, extend MADDPG first because the current N=100 quick run is unstable at evaluation.
- If a full day is available, run MAPPO/MADDPG over the paper's main tasks with multiple seeds and add longer N=100 curves/table rows.
- For further improvement, fix per-rollout random-state resetting inside
  `stackelberg/grouped_cem_stackelberg.py` and rerun CEM continuation from the
  current policy with multiple evaluation seeds. This is more promising than
  adding execution-time action tricks.
- Continue deep RL optimization only after the submission chain is safe. Promising directions are longer final horizon, better GDP-target reward shaping, safer late-stage government spending/tax constraints, and curriculum from the successful 300-year CEM policy.
