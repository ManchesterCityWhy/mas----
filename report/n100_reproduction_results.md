# N=100 MAPPO/MADDPG Reproduction Results

This note records the N=100 quick reproduction runs added after the small-scale baseline evidence.
The purpose is to satisfy the assignment's algorithm training/evaluation requirement at the largest planned scale for this coursework, not to claim full TaxAI paper-level convergence.

## Runs

- MAPPO: `task=social_welfare`, `N=100`, `training_steps=20000`, 300-year evaluation.
- MADDPG raw: `task=gdp`, `N=100`, `training_steps=12000`, deterministic evaluation without economic action constraints.
- MADDPG stabilized: the same saved model evaluated with a conservative economic action safety layer.

Figure: `report/figures/n100_mappo_maddpg_final_effects.png`

## Summary

| policy | task | years | per-capita GDP | welfare | wealth Gini | income Gini |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| harl_mappo_model | social_welfare | 300.0 | 1,782,429.19 | 293.8328 | 0.4940 | 0.5124 |
| maddpg_n100_gdp | gdp | 1.0 | 3,851,913.40 | 0.9788 | 0.7610 | 0.2687 |
| maddpg_n100_gdp_stabilized | gdp | 296.2 | 1,932,260.90 | 285.7874 | 0.4526 | 0.6478 |

## Interpretation

MAPPO completed the 300-year N=100 evaluation and provides the stronger N=100 baseline evidence in this quick run.
The raw MADDPG policy successfully trains and saves N=100 model files, but it terminates immediately during evaluation because the learned first-step actions violate TaxAI's resource feasibility condition.
The stabilized MADDPG evaluation keeps the same neural policy but clips economically dangerous actions: minimum household saving, maximum household labor, minimum tax rates, and maximum government spending. This raises evaluation length from 1.0 year to about 296 years in the current quick run.
This should be framed as a diagnosis and mitigation, not as a fully converged paper-level MADDPG result. A stronger MADDPG result would require training with the safety layer or a terminal-penalty reward, plus a much longer budget closer to the TaxAI paper.
