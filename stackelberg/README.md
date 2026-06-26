# Stackelberg large-N TaxAI experiment

This folder contains the task-specific implementation and outputs for the
large-population government-household Stackelberg experiment.

## Method

- Government: major/leader policy over aggregate economic statistics.
- Households: minor/follower policy with wealth-productivity-liquidity grouped heterogeneity.
- Large-N handling: grouped mean-field state summaries instead of one actor per household.
- Search: CEM-style elite policy search, not plain SGD.

The implementation is in `grouped_stackelberg.py` and reuses the upstream TaxAI
environment through the existing project utilities.

## Commands

Stable 120-year run:

```bash
python -m stackelberg.grouped_stackelberg \
  --n-households 10000 \
  --iterations 4 --candidates 8 --elites 3 \
  --train-episode-length 100 --eval-episode-length 120 \
  --seed 71 --eval-seed 29
```

High-growth 60-year run:

```bash
python -m stackelberg.grouped_stackelberg \
  --n-households 10000 \
  --iterations 3 --candidates 8 --elites 3 \
  --train-episode-length 60 --eval-episode-length 60 \
  --seed 101 --eval-seed 29 \
  --model-dir stackelberg/models/grouped_stackelberg_highgrowth_10000 \
  --training-output stackelberg/results/grouped_stackelberg_training_highgrowth_10000.csv \
  --step-output stackelberg/results/grouped_stackelberg_step_metrics_highgrowth_10000.csv \
  --group-output stackelberg/results/grouped_stackelberg_group_metrics_highgrowth_10000.csv \
  --summary-output stackelberg/results/grouped_stackelberg_metrics_highgrowth_10000.csv
```

High-growth CEM continuation, 300-year target:

```bash
python -m stackelberg.grouped_stackelberg \
  --n-households 10000 \
  --iterations 12 \
  --candidates 32 \
  --elites 8 \
  --candidate-repeats 1 \
  --train-episode-length 300 \
  --eval-episode-length 300 \
  --gdp-target 10000000 \
  --welfare-target 200000 \
  --warm-start-policy stackelberg/models/grouped_stackelberg_highgrowth_10000/best_policy.json \
  --seed 101 \
  --eval-seed 29 \
  --model-dir stackelberg/models/grouped_stackelberg_cem300_10000 \
  --training-output stackelberg/results/grouped_stackelberg_training_cem300_10000.csv \
  --step-output stackelberg/results/grouped_stackelberg_step_metrics_cem300_10000.csv \
  --group-output stackelberg/results/grouped_stackelberg_group_metrics_cem300_10000.csv \
  --summary-output stackelberg/results/grouped_stackelberg_metrics_cem300_10000.csv
```

## Current results

Stable 120-year result:

- `n_households`: 10000
- `years`: 120
- `per_capita_gdp`: 8.404e6
- `final_per_capita_gdp`: 5.292e6
- `wealth_gini`: 0.478
- `income_gini`: 0.491
- `gdp_target_met`: true

High-growth 60-year result:

- `n_households`: 10000
- `years`: 60
- `per_capita_gdp`: 1.028e7
- `final_per_capita_gdp`: 7.900e6
- `wealth_gini`: 0.435
- `income_gini`: 0.431
- `gdp_target_met`: true

For new CEM runs, `average_social_welfare` is the time average of summed
household welfare across all households. `mean_household_utility` is reported
separately for the per-household value.

## Output files

- Stable summary: `results/grouped_stackelberg_metrics_10000.csv`
- Stable step metrics: `results/grouped_stackelberg_step_metrics_10000.csv`
- Stable group metrics: `results/grouped_stackelberg_group_metrics_10000.csv`
- Stable best policy: `models/grouped_stackelberg_10000/best_policy.json`
- High-growth summary: `results/grouped_stackelberg_metrics_highgrowth_10000.csv`
- High-growth step metrics: `results/grouped_stackelberg_step_metrics_highgrowth_10000.csv`
- High-growth group metrics: `results/grouped_stackelberg_group_metrics_highgrowth_10000.csv`
- High-growth best policy: `models/grouped_stackelberg_highgrowth_10000/best_policy.json`

## Deep RL implementation

`deep_rl_stackelberg.py` implements the CEM-initialized grouped mean-field deep
RL plan:

- CEM is used only for warm start, teacher rollouts, and early action mixing.
- Final evaluation uses `alpha=1.0`, so actions come from the deep policy only.
- Government uses a KL/PPO-style actor-critic over economic panel features.
- Households use a shared group-conditioned actor-critic with stratified group
  sampling instead of 10000 independent actors.
- The output includes paper-style welfare based on raw household utility, plus
  the old sigmoid welfare sum for comparison.

Command used for the current deep RL run:

```bash
python -m stackelberg.deep_rl_stackelberg \
  --n-households 10000 \
  --teacher-n-households 10000 \
  --phase1-n-households 1000 \
  --outer-updates 32 \
  --phase1-updates 4 \
  --teacher-horizon 80 \
  --phase1-horizon 80 \
  --train-horizon 100 \
  --eval-horizon 100 \
  --final-horizon 100 \
  --bc-epochs 80 \
  --teacher-mode highgrowth \
  --household-samples 1536 \
  --eval-seeds 29 31 37 \
  --ppo-epochs 2 \
  --ppo-batch-size 1536 \
  --bc-batch-size 2048 \
  --hidden-size 192 \
  --eval-interval 4 \
  --gov-lr 2e-5 \
  --house-lr 2e-5
```

Current deep RL result:

- `n_households`: 10000
- `years`: 100
- `per_capita_gdp`: 8.142e6
- `paper_average_social_welfare`: 1.433e5
- `wealth_gini`: 0.506
- `income_gini`: 0.504
- `alpha`: 1.0
- `gdp_target_met`: false
- `welfare_target_met`: true
- `years_target_met`: true

Deep RL output files:

- Summary: `results/deep_rl_stackelberg_metrics_10000.csv`
- Step metrics: `results/deep_rl_stackelberg_step_metrics_10000.csv`
- Group metrics: `results/deep_rl_stackelberg_group_metrics_10000.csv`
- Training curves: `results/deep_rl_stackelberg_training_curves_10000.csv`
- Model: `models/deep_rl_stackelberg_10000/final_deep_rl_policy.pt`

The current deep RL implementation is stable and deep-only at evaluation time,
but it has not yet achieved the stricter `per_capita_gdp > 1e7` target over
100 years. Diagnostic grid runs show that policies reaching `1e7+` GDP tend to
terminate around 45-60 years, while complete 100-year policies are lower-GDP.
