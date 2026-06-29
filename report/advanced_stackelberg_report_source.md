# TaxAI Optimal Tax Design: Grouped Mean-Field Stackelberg Policy Search

## Abstract

This report studies the TaxAI optimal tax design task from the course multi-agent reinforcement learning assignment. The project first preserves a baseline reproduction line, including fixed tax heuristics, MADDPG-style policies, enhanced-observation MADDPG, and HARL-HATRPO/MAPPO wrappers. It then develops an advanced large-population method that models the government-household interaction as a Stackelberg game. The final method combines grouped mean-field household representation with Cross-Entropy Method (CEM) policy search over interpretable economic parameters.

The best checked-in result is the CEM grouped Stackelberg policy with 10,000 households and a 300-year horizon. It completes the full rollout with per-capita GDP 23,745,564, final per-capita GDP 25,137,933, wealth Gini 0.4941, income Gini 0.5159, GDP target met = True, and welfare target met = True. A CEM-initialized deep RL extension is also implemented and evaluated with alpha = 1.0, meaning deep-policy-only final actions, but it has not yet matched the GDP performance of CEM.

## 1. Assignment And Problem Setting

The selected assignment topic is TaxAI optimal tax design. The coursework asks for a complete multi-agent reinforcement learning workflow: algorithm design or baseline reproduction, training and evaluation, saved models, result analysis, source code, and a demo recording. The innovation prompt explicitly highlights two difficult directions: large-scale household handling and heterogeneous government-household decision making. In TaxAI, these two directions naturally meet because one government policy affects many heterogeneous households over a long economic horizon.

The government observes aggregate economic statistics and chooses tax and spending actions. Households observe private economic states and choose saving and labor actions. The government and households therefore have different observation spaces, action spaces, and optimization incentives. This motivates a Stackelberg formulation: the government is treated as a leader that sets tax and public spending policy, while households are followers that react through labor and saving behavior.

## 2. Baseline Reproduction

Stage 1 keeps the baseline reproduction evidence separate from the innovation result. The baseline table includes fixed heuristic tax policies, an enhanced responsive tax heuristic, MADDPG, enhanced-observation MADDPG, HARL-HATRPO, and a new HARL-MAPPO reproduction. These results are summarized in `results/baseline_reproduction_metrics.csv`.

The strongest archived baseline-style result is:

- method: HARL-MAPPO reproduction
- policy: harl_mappo_model
- households: 10
- years: 300.0
- per-capita GDP: 2,574,371
- average social welfare: 294.4
- wealth Gini: 0.4411
- income Gini: 0.4525

This baseline completes the 300-year small-scale TaxAI setting and is useful as evidence that the reproduction workflow is present. The comparison with the CEM result should be framed carefully: the baselines are reproduced on the 10-household setting, while the innovation result targets a much larger 10,000-household Stackelberg extension.

## 3. Grouped Mean-Field Stackelberg Method

The main innovation is a grouped mean-field Stackelberg method. Instead of creating one independent actor for every household, the method groups households by economically meaningful distributional features:

```
wealth decile x productivity quintile x liquidity indicator
```

This gives at most 10 x 5 x 2 = 100 groups. The grouping keeps important household heterogeneity while avoiding the cost and instability of directly representing 10,000 independent agents.

The government policy is parameterized as a function of aggregate economic statistics, inequality, GDP gap, time phase, and resource pressure. It outputs five action dimensions: income tax level, income tax shape, wealth tax level, wealth tax shape, and government spending. The household response policy is parameterized as a function of productivity, wealth, ranks, liquidity, and group identity, and outputs saving and labor behavior.

## 4. CEM Policy Search

The CEM search operates in a 41-dimensional interpretable policy-parameter space. Each candidate parameter vector defines a complete government-household response rule. Candidate policies are sampled from a bounded Gaussian distribution, rolled out in TaxAI, scored by long-horizon economic performance, and filtered through elite selection. The elite candidates then update the next sampling distribution.

The scoring function rewards completion, per-capita GDP, final per-capita GDP, and welfare, while penalizing early termination, GDP target gaps, welfare gaps, and inequality. The implementation also uses seed policies, bounded parameters, antithetic sampling, smoothed mean/std updates, and a minimum standard deviation floor. This makes the method more stable than pure random search and more interpretable than a fully black-box neural policy.

## 5. Deep RL Extension

The deep RL line uses the successful CEM policy as a teacher. It contains behavior cloning warm start, grouped mean-field features, government and household actor-critic networks, PPO-style clipped updates, and Stackelberg-style alternating training. Final evaluation uses alpha = 1.0, so the executed actions come from the deep policy rather than a CEM mixture.

The current deep RL result is stable but weaker than CEM:

- households: 10000
- years: 100
- per-capita GDP: 8,142,086
- final per-capita GDP: 4,939,080
- wealth Gini: 0.5059
- income Gini: 0.5037
- GDP target met: False
- welfare target met: True

This suggests that CEM teacher initialization helps stabilize large-N deep policies, but long-horizon GDP optimization remains difficult for deep RL.

## 6. Main Result

The strongest result is the CEM grouped Stackelberg policy:

- households: 10000
- years: 300
- per-capita GDP: 23,745,564
- final per-capita GDP: 25,137,933
- mean household utility: 13.16
- wealth Gini: 0.4941
- income Gini: 0.5159
- completed: True
- GDP target met: True
- final GDP target met: True
- welfare target met: True

The result completes 300 years with 10,000 households and reaches the GDP, final GDP, and welfare targets. It is therefore the main result to emphasize in the final presentation and demo.

## 7. Analysis

The CEM method works well because it searches a structured economic policy space instead of learning an unconstrained black-box policy from scratch. Its parameters encode government responses to inequality, GDP gap, time phase, and resource pressure, and household responses to wealth, productivity, liquidity, and group membership. This reduces the exploration burden and gives the search stable long-horizon behavior.

The baseline results are useful but smaller in scale. MAPPO and HATRPO both complete the 300-year 10-household setting under the stable TaxAI-HARL wrapper, while the CEM method is the best large-N result. The deep RL extension is important as an exploratory bridge between CEM and neural MARL, but it currently underperforms CEM on GDP.

## 8. Limitations And Future Work

The main limitation is that the strongest result is a CEM policy-search result rather than a pure deep RL result. The comparison between small-scale baselines and large-N CEM is also not a perfectly controlled same-scale ablation. In addition to the ablation plan, the project now includes evaluation-only component ablations for the final CEM policy. These show that removing government adaptive feedback causes early termination, removing late-phase feedback sharply reduces final GDP, and replacing the final CEM policy with a seed policy loses substantial GDP. Resource feedback and household heterogeneity show GDP-inequality trade-offs, which is reported as a limitation rather than hidden.

## 9. Macro Regulation Layer

We further add an execution-time macro regulation layer on top of the grouped Stackelberg policy. The regulator exposes four interpretable mechanisms: countercyclical fiscal adjustment, debt/GDP sustainability control, automatic stabilizers for inequality and bottom-income stress, and a resource-feasibility shield. This layer does not retrain the CEM policy; it modifies government actions using macro signals before execution.

The corrected three-seed macro ablation shows that no external regulator clearly dominates the original CEM policy on the combined score. The best GDP variant is M2 / debt_sustainability_rule, which changes average per-capita GDP by 197,671 but also changes welfare and inequality. The execution-trick sweep similarly finds only small post-hoc gains: T4 / growth_tax_relief changes score by 0.0008603. The policy-simplification sweep finds P7 / strong_late_tax_no_resource with score delta 0.002442, mostly by improving welfare and inequality rather than GDP.

We then add a targeted late-tax grid search around the final CEM policy. A seven-seed robustness evaluation confirms a stable trade-off rather than a universal improvement: L14 / late_tax_i+0.012_w-0.020 gives the best combined score with delta 0.00229; L16 / late_tax_i+0.012_w+0.040 raises GDP by 151,997 but lowers welfare and worsens Gini; L1 / late_tax_i-0.012_w-0.040 raises welfare by 1,831,880 and L1 / late_tax_i-0.012_w-0.040 gives the lowest wealth Gini. These results are useful as analysis and future warm-start ideas, not as a replacement for the main CEM policy.

## References

- TaxAI: Foundation Model for Economic Policy Design.
- Schulman et al., Proximal Policy Optimization Algorithms.
- Mnih et al., Human-level control through deep reinforcement learning.
- Haarnoja et al., Soft Actor-Critic Algorithms and Applications.
- Cross-Entropy Method literature for stochastic policy search and rare-event optimization.
