# Policy Simplification Sweep Results

This sweep tests whether the checked-in CEM policy contains redundant or over-conservative feedback terms. It modifies interpretable CEM parameters and evaluates without retraining.

Setting: `N=10000`, horizon `300`, task `gdp_gini`, seeds `29,31,37`.

| ID | Variant | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP | Delta Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | reference_cem_policy | 300.0 | 22,960,588.91 | 24,307,640.96 | 39,416,306.34 | 0.4871 | 0.00 | 0.000 |
| P1 | remove_resource_feedback | 300.0 | 22,960,588.91 | 24,307,640.96 | 39,416,306.34 | 0.4871 | 0.00 | 0.000 |
| P2 | remove_household_heterogeneity | 300.0 | 22,960,588.91 | 24,307,640.96 | 39,416,306.34 | 0.4871 | 0.00 | 0.000 |
| P3 | remove_resource_and_household_heterogeneity | 300.0 | 22,960,588.91 | 24,307,640.96 | 39,416,306.34 | 0.4871 | 0.00 | 0.000 |
| P4 | remove_gini_feedback | 300.0 | 22,960,588.91 | 24,307,640.96 | 39,416,306.34 | 0.4871 | 0.00 | 0.000 |
| P5 | growth_lean_no_resource | 300.0 | 22,817,083.02 | 24,145,499.57 | 40,198,046.45 | 0.4734 | -143,505.89 | 0.002 |
| P6 | growth_lean_no_resource_no_heterogeneity | 300.0 | 22,817,083.02 | 24,145,499.57 | 40,198,046.45 | 0.4734 | -143,505.89 | 0.002 |
| P7 | strong_late_tax_no_resource | 300.0 | 22,829,800.87 | 24,162,388.88 | 40,137,849.20 | 0.4738 | -130,788.04 | 0.002 |

## Takeaways

- Best score: `P7` / `strong_late_tax_no_resource` with score delta `0.002`.
- Best GDP: `P0` / `reference_cem_policy` with GDP delta `0.00`.
- These are post-hoc parameter simplifications, so they are useful as analysis and candidate policies for a future CEM warm start.
