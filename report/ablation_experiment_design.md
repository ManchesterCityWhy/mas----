# Ablation Experiment Design

These ablations are designed to strengthen the analysis of the grouped mean-field Stackelberg method. A0 is the checked-in reference; A1-A9 isolate representation, Stackelberg structure, policy feedback, search procedure, safety constraints, and deep-RL teacher effects.

| ID | Group | Variant | Main Question | Key Metrics |
|---|---|---|---|---|
| A0 | reference | Full grouped mean-field Stackelberg CEM | Best stability/GDP trade-off; serves as the reference row. | years, per_capita_gdp, final_per_capita_gdp, wealth_gini, income_gini, welfare_target_met |
| A1 | large-N representation | Coarser household grouping | Faster but less heterogeneous; may reduce GDP and make group outcomes less fair. | GDP loss, Gini drift, runtime, completion years |
| A2 | large-N representation | No grouped mean-field heterogeneity | Tests whether group heterogeneity is necessary; expected to hurt inequality and final GDP. | per_capita_gdp, income_gini, wealth_gini, group utility spread |
| A3 | Stackelberg structure | Government-only policy search | Separates leader-policy improvement from adaptive follower response. | GDP, welfare, early termination rate |
| A4 | policy feedback | Remove inequality feedback | Should improve or preserve GDP in some runs but weaken distributional control. | wealth_gini, income_gini, GDP |
| A5 | policy feedback | Remove GDP-gap feedback | Tests whether dynamic macro feedback drives the high final GDP. | final_per_capita_gdp, completion, tax volatility |
| A6 | search algorithm | Random search instead of CEM elite update | Expected to show CEM is more sample-efficient than unguided random search. | best score by iteration, target hit rate |
| A7 | search algorithm | No warm-start policy | Quantifies how much of final performance comes from curriculum/warm start. | best score, years, GDP target hit rate |
| A8 | safety and constraints | No late/resource pressure constraints | Expected to increase instability or early termination under long horizons. | termination year, final GDP, government spending, consumption pressure |
| A9 | deep RL extension | Deep RL without CEM teacher | Tests whether CEM teacher is essential for stabilizing deep policy learning. | GDP, years, tax volatility, final alpha |

Recommended reporting protocol:

1. Keep seeds, horizon, target thresholds, and evaluation metrics fixed against A0.
2. Report both average and final per-capita GDP because some policies grow early but collapse late.
3. Report Wealth/Income Gini and group utility spread to avoid optimizing GDP at the cost of household heterogeneity.
4. For CEM variants, plot best score by iteration and target-hit rate; for deep RL variants, plot evaluation GDP/reward by update.
5. Treat A9 as a stability ablation: if random deep RL fails while CEM-teacher deep RL completes, the teacher is justified even when final GDP is below CEM.

Machine-readable plan: `results/ablation_experiment_plan.csv`.
