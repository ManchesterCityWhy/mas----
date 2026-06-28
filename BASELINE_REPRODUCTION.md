# Baseline Reproduction Evidence

This note records the Stage 1 reproduction evidence for the TaxAI coursework.
The purpose is to separate the baseline reproduction line from the advanced
Stackelberg innovation line.

## What Counts As Baseline Here

The baseline reproduction table covers:

- Fixed heuristic tax policies: `free_market`, `low_tax_growth`, `balanced_tax`, and `redistributive_tax`.
- An enhanced-observation responsive tax heuristic: `gini_responsive_tax`.
- Original TaxAI-style MADDPG model evaluation: `maddpg_model`.
- Enhanced-observation MADDPG model evaluation: `enhanced_maddpg_model`.
- HARL-HATRPO TaxAI wrapper evaluation: `harl_hatrpo_model`.
- HARL-MAPPO TaxAI wrapper reproduction: `harl_mappo_model`.

The archived baseline metrics are written to:

```text
results/baseline_reproduction_metrics.csv
```

The comparison table against the advanced Stackelberg results is written to:

```text
results/baseline_vs_innovation_metrics.csv
```

## Best Baseline Result

The strongest baseline-style result in the archived table is:

```text
method = HARL-HATRPO stable
policy = harl_hatrpo_model
n_households = 10
years = 300
per_capita_gdp = 2,505,951.70
average_social_welfare = 295.08
wealth_gini = 0.4220
income_gini = 0.4364
```

This is a useful reproduction result because it completes the 300-year TaxAI
episode and outperforms the other archived baselines on GDP.

The new MAPPO reproduction also completes the 300-year evaluation:

```text
method = HARL-MAPPO reproduction
policy = harl_mappo_model
n_households = 10
training_steps = 12000
years = 300
per_capita_gdp = 2,574,371.30
average_social_welfare = 294.40
wealth_gini = 0.4411
income_gini = 0.4525
```

This makes MAPPO a proper reproduced baseline in the same stable TaxAI-HARL
wrapper family as HATRPO. It is close to HATRPO on welfare and GDP, but HATRPO
keeps a lower wealth Gini in the archived 72k-step run.

## Paper-Aligned Supplement

The current MAPPO/MADDPG rows should be described as functional reproductions,
not as full TaxAI paper-level reproductions. The original paper compares more
algorithms, uses `N=100` for the main baseline table, includes multiple tasks
and training curves, and analyzes MADDPG microeconomic behavior under the GDP
task.

This cleanup adds explicit N=100 entry points:

```bash
./scripts/run_paper_mappo_n100.sh
./scripts/run_paper_maddpg_n100.sh
python3 scripts/make_paper_reproduction_gap.py
```

The MAPPO wrapper has been smoke-checked at `N=100`: it creates 101 agents,
local observations of shape `(101, 9)`, and shared observations of shape
`(101, 207)`. The long training runs are intentionally separate from the
checked-in quick results so they do not overwrite the small-scale evidence.

The N=100 quick reproduction has also been run:

```text
MAPPO social_welfare N=100: years = 300, per_capita_gdp = 1,782,429.19,
wealth_gini = 0.4940, income_gini = 0.5124

MADDPG gdp N=100: model and group metrics saved, but quick-run evaluation
terminates at years = 1.0, so this is undertrained evidence rather than a
strong final policy.
```

The N=100 summary is written to:

```text
results/n100_reproduction_metrics.csv
report/n100_reproduction_results.md
report/figures/n100_mappo_maddpg_final_effects.png
```

## Comparison With Innovation

The advanced CEM grouped Stackelberg result is much stronger on the large-N
target:

```text
method = Grouped mean-field Stackelberg
policy = cem_grouped_stackelberg
n_households = 10000
years = 300
per_capita_gdp = 23,745,563.92
final_per_capita_gdp = 25,137,932.99
gdp_target_met = True
final_gdp_target_met = True
welfare_target_met = True
```

This comparison should be framed carefully in the report: the baseline table
shows the reproduced TaxAI workflow on the small standard setting, while the
innovation table shows the large-N Stackelberg extension. The main value of
Stage 1 is to demonstrate that the project did not skip reproduction before
moving to the grouped mean-field Stackelberg method.

## Current Limitations

- The current local Python environment does not include the full numerical stack
  needed to rerun MADDPG/HARL evaluation from scratch.
- The old `results/final_metrics.csv` and some old baseline figures are deleted
  in the current working tree, so this pass preserves the archived metrics in
  new explicit reproduction files instead of reverting unrelated worktree state.
- Baseline welfare values are not directly comparable to the large-N CEM
  cumulative welfare values; the report should compare GDP, completion, and
  qualitative stability more prominently.
- The paper-level MAPPO/MADDPG gap is now documented in
  `report/paper_reproduction_gap_analysis.md` and
  `results/paper_reproduction_gap_matrix.csv`.

## Commands

Regenerate the Stage 1 reproduction evidence:

```bash
python3 scripts/summarize_baseline_reproduction.py
python3 scripts/make_baseline_figures.py
python3 scripts/make_comparison_analysis.py
python3 scripts/make_paper_reproduction_gap.py
python3 scripts/verify_baseline_reproduction.py
```
