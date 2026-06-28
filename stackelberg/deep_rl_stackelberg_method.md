# Deep RL Stackelberg 10000-Household Run

This note describes the full method used to generate:

`stackelberg/results/deep_rl/deep_rl_stackelberg_metrics_10000.csv`

The implementation is:

`stackelberg/deep_rl_stackelberg.py`

The method has six layers:

1. CEM teacher policy
2. Large-N grouped mean-field state representation
3. Behavior cloning warm start
4. Deep RL actor-critic policies
5. Stackelberg-style alternating updates
6. Deep-only final evaluation

## 1. CEM Teacher Policy

The run starts from the existing CEM high-growth policy:

`stackelberg/models/grouped_stackelberg_highgrowth_10000/best_policy.json`

CEM is not the final policy. It is used only for:

- generating teacher rollouts,
- initializing the deep actors,
- stabilizing early exploration through action mixing.

The CEM policy is a parameterized rule policy. It maps aggregate economic
statistics to government tax actions and maps household private states to
saving/labor actions.

Government CEM action:

```text
tax_action = f_CEM(economic_panel)
```

Household CEM action:

```text
household_action_i = f_CEM(private_state_i, wealth_rank_i, productivity_rank_i, liquidity_i)
```

The CEM policy was obtained by sampling candidate policy parameters, rolling
them out in the TaxAI environment, selecting elite candidates, and updating the
sampling distribution. In this deep RL run, CEM is treated as a teacher rather
than an optimizer.

## 2. Grouped Mean-Field Representation

The environment has `N=10000` households, so the method does not build 10000
independent actor networks.

Each household is represented by:

- productivity,
- wealth,
- wealth rank,
- productivity rank,
- liquidity-constrained indicator,
- group id.

Households are grouped by:

```text
wealth decile x productivity quintile x liquidity indicator
```

This gives at most `10 x 5 x 2 = 100` household groups.

The government and critics do not observe a full joint state of 10000
households. They observe a fixed-size economic panel:

- per-capita GDP,
- GDP growth,
- wage rate,
- interest rate,
- aggregate capital,
- aggregate labor,
- wealth Gini,
- income Gini,
- mean wealth,
- mean income,
- mean productivity,
- mean labor,
- mean saving,
- mean consumption,
- mean tax,
- top/bottom wealth and income shares,
- wealth/income/productivity percentiles,
- time fraction and remaining horizon fraction.

This is the mean-field approximation: the population is summarized by
distributional statistics and group summaries instead of all individual states.

## 3. Behavior Cloning Warm Start

Before reinforcement learning, the deep networks are trained to imitate CEM.

Teacher rollout generation:

1. Run the CEM high-growth policy in the TaxAI environment.
2. Record economic panel features.
3. Record government CEM actions.
4. Record sampled household/group features.
5. Record household CEM saving/labor actions.

Behavior cloning objective:

```text
L_BC = MSE(government_actor(obs_g), cem_gov_action)
     + MSE(household_actor(obs_h), cem_household_action)
```

This makes the initial deep policy feasible. It avoids starting from random
actions, which usually causes early termination in TaxAI.

## 4. Deep RL Policies

The deep RL policy has four neural modules.

Government actor:

```text
GovernmentActor(economic_panel) -> 5D continuous action
```

The 5 dimensions are:

- income tax level,
- income tax shape,
- wealth tax level,
- wealth tax shape,
- government spending.

Government critic:

```text
GovernmentCritic(economic_panel) -> V_g
```

Household actor:

```text
HouseholdActor(private_state, group_features, gov_action, economic_panel)
  -> 2D continuous action
```

The 2 dimensions are:

- saving action,
- labor action.

Household critic:

```text
HouseholdCritic(household_context) -> V_h
```

The actors are Gaussian policies with tanh-bounded means. During training, they
sample actions. During final evaluation, they use deterministic mean actions.

## 5. Stackelberg-Style Training And PPO Updates

Training follows a leader-follower structure.

At each rollout step:

1. Build the economic panel.
2. Government actor proposes a tax/spending action.
3. Household actor observes the government action and proposes saving/labor.
4. TaxAI executes the joint action.
5. Rewards and metrics are recorded.

Early in training, action mixing is used:

```text
action = (1 - alpha) * CEM_action + alpha * deep_action
```

The schedule is:

- early training: `alpha` starts near `0.1`,
- middle training: `alpha` increases,
- late training: `alpha = 1.0`.

When `alpha = 1.0`, CEM no longer affects executed actions.

Policy updates use PPO-style clipped actor-critic updates.

For each collected batch:

1. Compute returns.
2. Compute advantages:

```text
A = return - V(obs)
```

3. Normalize advantages.
4. Compute PPO ratio:

```text
r = exp(log pi_new(a|s) - log pi_old(a|s))
```

5. Optimize clipped policy objective:

```text
L_policy = -min(r A, clip(r, 1-eps, 1+eps) A)
```

6. Add value loss:

```text
L_value = MSE(V(obs), return)
```

7. Add entropy bonus.
8. Apply gradient clipping.

Household updates use stratified group sampling:

- sample households from each group,
- update the shared household actor and critic,
- avoid letting majority groups dominate training.

Government updates use the government trajectory:

- update government actor,
- update government critic,
- use the same PPO clipping and value loss machinery.

This is HAPPO/HATRPO-style in spirit because policy updates are stabilized with
clipping, advantage normalization, value normalization behavior, and controlled
updates, while the large household population is handled through grouped
mean-field summaries.

## 6. Rewards And Metrics

The training reward is multi-objective.

Government reward includes:

- log GDP term,
- bonus for approaching the `1e7` GDP target,
- paper welfare term,
- Gini penalty,
- GDP gap penalty,
- early termination penalty.

Household reward includes:

- raw household utility,
- GDP bonus,
- Gini penalty,
- GDP gap penalty.

The final CSV reports:

- `per_capita_gdp`,
- `final_per_capita_gdp`,
- `years`,
- `paper_average_social_welfare`,
- `sigmoid_welfare_sum`,
- `wealth_gini`,
- `income_gini`,
- `tax_volatility`.

Paper welfare is computed as:

```text
paper_average_social_welfare
  = mean_t sum_i raw_utility_i
```

For the current TaxAI parameters, `CRRA=1` and `IFE=2`, so:

```text
raw_utility_i
  = log(consumption_i) - (1 / 3) * working_hours_i^3
```

The older `sigmoid_welfare_sum` is different:

```text
sigmoid_welfare_sum
  = sum_t mean_i sigmoid(raw_utility_i)
```

## Final Evaluation

The final evaluation is deep-only:

```text
alpha = 1.0
```

This means:

```text
executed_action = deep_action
```

CEM is not mixed into the final policy.

## Command Used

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

## Current Result

The current deep-only run reaches:

- `N = 10000`
- `years = 100`
- `per_capita_gdp = 8.142e6`
- `paper_average_social_welfare = 1.433e5`
- `wealth_gini = 0.506`
- `income_gini = 0.504`
- `alpha = 1.0`

It satisfies the years and paper-welfare targets, but not the stricter
`per_capita_gdp > 1e7` target.
