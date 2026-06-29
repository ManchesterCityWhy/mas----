# Macro Regulation Ablation Results

This evaluation adds an explicit macro regulation layer on top of the checked-in grouped Stackelberg CEM policy. The regulator does not retrain the policy; it modifies government actions at execution time using macroeconomic signals.

Setting: `N=10000`, horizon `300`, task `gdp_gini`, seeds `29,31,37`.
Figure: `report/figures/macro_regulation_ablation_results.png`.

| ID | Variant | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP | Delta Score | Interpretation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| M0 | no_extra_macro_regulation | 300.0 | 22,960,588.91 | 24,307,640.96 | 39,416,306.34 | 0.4871 | 0.00 | 0.00 | 作为参考；已有 GDP/Gini/time/resource 反馈，但没有独立宏观调控层。 |
| M1 | countercyclical_fiscal_rule | 300.0 | 23,034,283.34 | 24,345,212.05 | 39,105,314.46 | 0.4923 | 73,694.43 | -0.00 | 预期降低 GDP 下行风险，提高最终 GDP 或完成稳定性。 |
| M2 | debt_sustainability_rule | 300.0 | 23,158,259.54 | 24,418,884.93 | 38,451,670.60 | 0.5027 | 197,670.63 | -0.00 | 预期降低过度支出和资源压力，但可能牺牲短期 GDP。 |
| M3 | automatic_stabilizer | 300.0 | 23,077,650.65 | 24,434,050.59 | 38,349,217.74 | 0.4923 | 117,061.74 | -0.00 | 预期改善分配指标，但可能和增长目标存在权衡。 |
| M4 | resource_feasibility_shield | 300.0 | 22,799,532.66 | 24,135,721.54 | 39,436,670.42 | 0.4867 | -161,056.26 | -0.01 | 预期降低提前终止风险，是对 MADDPG 失败模式的显式防护。 |
| M5 | full_macro_regulation_layer | 300.0 | 23,143,277.47 | 24,375,206.58 | 37,252,110.73 | 0.5096 | 182,688.55 | -0.02 | 预期获得更稳健的长期表现，若 GDP 不升高，也应改善波动/安全解释性。 |

## Main Takeaways

- Baseline M0 reaches average GDP `22,960,588.91` and final GDP `24,307,640.96` without the extra regulation layer.
- Best score is `M0` / `no_extra_macro_regulation` with score delta `0.00` versus M0.
- Best average GDP is `M2` / `debt_sustainability_rule` with GDP delta `197,670.63` versus M0.
- A positive result here should be interpreted as improved execution-time policy control rather than a fully retrained algorithmic gain.
- If a macro rule lowers GDP but improves Gini or completion, it is still useful evidence of controllable growth-equity-safety trade-offs.

The macro layer is most useful as an interpretable policy regulator: it exposes explicit countercyclical, fiscal sustainability, redistribution, and resource-feasibility mechanisms that can be ablated independently.
