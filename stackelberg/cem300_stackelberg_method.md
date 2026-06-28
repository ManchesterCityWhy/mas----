# CEM 300-Year Stackelberg Method

This note documents the CEM version used to generate:

`stackelberg/results/cem/grouped_stackelberg_metrics_cem300_10000.csv`

The implementation is:

`stackelberg/grouped_stackelberg.py`

## Target

The successful run uses:

- `N = 10000`
- `years = 300`
- `gdp_target = 1e7`
- `welfare_target = 2e5`
- `welfare_aggregation = cumulative`
- `normalize_productivity = True`

Final result:

```text
years = 300
per_capita_gdp = 2.374556e7
final_per_capita_gdp = 2.513793e7
average_social_welfare = 3.947243e7
average_raw_social_welfare = 1.315748e5
total_social_welfare = 3.947243e7
gdp_target_met = True
final_gdp_target_met = True
welfare_target_met = True
completed = True
```

## Method Summary

This version is pure CEM. It does not use deep RL.

CEM searches over a parameterized Stackelberg policy:

- Government is the leader.
- Households are followers.
- The population is represented through grouped mean-field statistics.
- Candidate policies are evaluated by full TaxAI rollouts.
- Elite candidates update the CEM sampling distribution.

## Policy Parameterization

The CEM candidate is a `PolicyParams` vector.

Government action maps aggregate panel statistics into:

- income tax level
- income tax shape
- wealth tax level
- wealth tax shape
- government spending

The government rule uses:

- inequality signal from wealth/income Gini
- time fraction over the 300-year horizon
- late-phase signal
- GDP gap signal
- resource pressure signal from consumption relative to GDP

Household action maps private and grouped states into:

- saving rate
- labor supply

Household features include:

- productivity
- wealth
- wealth rank
- productivity rank
- liquidity indicator
- group id

Households are grouped by:

```text
wealth decile x productivity quintile x liquidity indicator
```

This gives at most `10 x 5 x 2 = 100` groups.

## Large-N Environment Variant

For `N >= 1000`, the runner uses a fast large-N update path.

The successful 300-year run enables:

```text
--normalize-productivity
```

This keeps the large-N productivity process from drifting downward over a 300-year horizon. The output records this explicitly:

```text
env_variant = major_minor_grouped_mean_field_productivity_normalized
normalize_productivity = True
```

## Welfare Definition

Raw household utility is:

```text
u_i = log(consumption_i) - working_hours_i^3 / 3
```

Per-step raw social welfare is:

```text
sum_i u_i
```

This run uses cumulative welfare aggregation:

```text
average_social_welfare = sum_t sum_i u_i
```

The CSV also reports the per-year average raw welfare:

```text
average_raw_social_welfare = mean_t sum_i u_i
```

This distinction matters because `welfare_target = 2e5` is satisfied under the cumulative welfare target.

## CEM Candidate Generation

The search starts from several seed policies:

- default baseline policy
- stable CEM policy
- high-growth CEM policy
- high-saving/high-labor seed
- resource-pressure feedback seed
- late-phase tax stabilization seed

After the seed candidates, CEM samples Gaussian perturbations around the current mean parameter vector.

Sampling uses:

- bounded parameters
- antithetic sampling
- minimum standard deviation floor
- smoothed mean/std updates

## Scoring

Each candidate is rolled out for 300 years.

The score rewards:

- completed 300-year survival
- average per-capita GDP
- final per-capita GDP
- cumulative social welfare
- reaching all hard targets

The score penalizes:

- early termination
- GDP target gap
- welfare target gap
- wealth and income inequality

Hard success requires:

```text
completed == True
per_capita_gdp >= gdp_target
average_social_welfare >= welfare_target
```

The final CSV also reports:

```text
final_gdp_target_met = final_per_capita_gdp >= gdp_target
```

## Elite Selection

Elite selection is multi-objective.

The next CEM distribution is updated using candidates selected from:

- top overall score
- top completed candidates by GDP
- top candidates by GDP
- top candidates by welfare

This prevents the search from collapsing too early into either:

- high-GDP but short-lived candidates
- stable but low-GDP candidates

## Command Used

```bash
python -m stackelberg.grouped_stackelberg \
  --n-households 10000 \
  --iterations 1 \
  --candidates 32 \
  --elites 8 \
  --diverse-elites 3 \
  --candidate-repeats 1 \
  --train-episode-length 300 \
  --eval-episode-length 300 \
  --gdp-target 10000000 \
  --welfare-target 200000 \
  --welfare-aggregation cumulative \
  --normalize-productivity \
  --warm-start-policy stackelberg/models/grouped_stackelberg_highgrowth_10000/best_policy.json \
  --seed 121 \
  --eval-seed 29 \
  --model-dir stackelberg/models/grouped_stackelberg_cem300_10000 \
  --training-output stackelberg/results/cem/grouped_stackelberg_training_cem300_10000.csv \
  --step-output stackelberg/results/cem/grouped_stackelberg_step_metrics_cem300_10000.csv \
  --group-output stackelberg/results/cem/grouped_stackelberg_group_metrics_cem300_10000.csv \
  --summary-output stackelberg/results/cem/grouped_stackelberg_metrics_cem300_10000.csv
```

## Output Files

- Summary: `stackelberg/results/cem/grouped_stackelberg_metrics_cem300_10000.csv`
- Training candidates: `stackelberg/results/cem/grouped_stackelberg_training_cem300_10000.csv`
- Step metrics: `stackelberg/results/cem/grouped_stackelberg_step_metrics_cem300_10000.csv`
- Group metrics: `stackelberg/results/cem/grouped_stackelberg_group_metrics_cem300_10000.csv`
- Best policy: `stackelberg/models/grouped_stackelberg_cem300_10000/best_policy.json`
