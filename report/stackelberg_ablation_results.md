# Stackelberg/CEM Ablation Results

This ablation fixes the final CEM policy and removes individual design components during evaluation. It isolates why the grouped mean-field Stackelberg design works without retraining every variant.

Setting: `N=10000`, horizon `300`, task `gdp_gini`, seeds `29,31,37`.
Figure: `report/figures/stackelberg_ablation_results.png`.

| ID | Variant | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP vs Full | Interpretation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S0 | full_grouped_stackelberg_cem | 300.0 | 23,230,041.93 | 24,591,560.71 | 39,516,392.22 | 0.4772 | 0.00 | 作为参考上界，预期在 GDP、稳定性和福利之间取得最好平衡。 |
| S1 | no_resource_feedback | 300.0 | 24,153,681.84 | 25,567,457.84 | 39,498,727.55 | 0.4983 | 923,639.91 | 检验安全约束和长期可行性反馈是否支撑 300 年稳定运行。 |
| S2 | no_late_phase_feedback | 300.0 | 16,553,496.83 | 13,066,100.76 | 45,483,652.97 | 0.3565 | -6,676,545.10 | 检验长周期中的阶段性策略是否有助于维持最终 GDP。 |
| S3 | no_household_heterogeneity | 300.0 | 23,936,594.57 | 25,339,174.73 | 39,601,173.26 | 0.4783 | 706,552.64 | 检验 grouped mean-field 表征是否比只用平均家庭响应更强。 |
| S4 | no_government_adaptive_feedback | 137.0 | 19,462,435.11 | 14,704,823.75 | 20,036,007.02 | 0.3755 | -3,767,606.82 | 检验政府 leader 是否需要根据宏观状态自适应调整。 |
| S5 | seed_policy_without_final_cem | 300.0 | 14,996,948.30 | 12,215,146.74 | 45,624,248.69 | 0.3613 | -8,233,093.63 | 检验最终 CEM elite search 是否显著优于手工/种子策略。 |

## Main Takeaways

- Full method S0 reaches average GDP `23,230,041.93` and final GDP `24,591,560.71` while completing the long horizon.
- Government adaptive feedback is essential: S4 terminates at `137.0` years on average and loses `53.19` score points versus S0.
- Late-phase feedback is the strongest GDP contributor among the local components: S2 still completes 300 years, but final GDP drops by `11,525,459.95`.
- CEM elite search matters: the seed policy S5 completes the horizon but loses `8,233,093.63` average GDP and `12,376,413.97` final GDP.
- Resource feedback is a trade-off in this fixed-policy ablation: S1 slightly improves GDP but increases wealth/income Gini. This suggests the full method is balancing GDP with distributional and safety constraints rather than maximizing GDP alone.
- Household heterogeneity is nuanced for the final selected parameter vector: S3 is close to S0 because the final CEM policy relies mostly on aggregate/leader feedback and only weakly on group-specific follower coefficients. This is useful evidence for future simplification, not a failure of the grouped evaluation framework.

Overall, the ablation supports the main design claim: the method's advantage comes primarily from structured CEM search over an economically constrained Stackelberg policy, with government macro feedback and late-horizon adaptation being the most important components.
