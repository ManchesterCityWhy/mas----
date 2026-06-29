# Execution Trick Sweep Results

This sweep tests lightweight execution-time tricks on top of the checked-in CEM grouped Stackelberg policy. It does not retrain the policy.

Setting: `N=10000`, horizon `300`, task `gdp_gini`, seeds `29,31,37`.

| ID | Variant | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP | Delta Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | baseline_cem_execution | 300.0 | 22,960,588.91 | 24,307,640.96 | 39,416,306.34 | 0.4871 | 0.00 | 0.000 |
| T1 | resource_shield | 300.0 | 22,799,532.66 | 24,135,721.54 | 39,436,670.42 | 0.4867 | -161,056.26 | -0.013 |
| T2 | resource_shield_no_smoothing | 300.0 | 22,804,513.25 | 24,135,727.63 | 39,423,539.63 | 0.4870 | -156,075.67 | -0.013 |
| T3 | resource_shield_high_smoothing | 300.0 | 22,787,461.64 | 24,135,705.79 | 39,468,667.27 | 0.4859 | -173,127.27 | -0.013 |
| T4 | growth_tax_relief | 300.0 | 22,924,880.92 | 24,273,636.39 | 39,621,190.49 | 0.4836 | -35,707.99 | 0.001 |
| T5 | shield_growth_tax_relief | 300.0 | 22,764,468.55 | 24,102,423.61 | 39,638,416.12 | 0.4833 | -196,120.36 | -0.012 |
| T6 | shield_late_labor_boost | 300.0 | 22,915,615.69 | 24,283,076.23 | 39,434,959.26 | 0.4867 | -44,973.22 | -0.003 |

## Takeaways

- Best score: `T4` / `growth_tax_relief` with score delta `0.001`.
- Best GDP: `T0` / `baseline_cem_execution` with GDP delta `0.00`.
- Tricks that help here should be treated as execution-time policy controls. They are cheap to validate and good for analysis, but they are not substitutes for retraining.
