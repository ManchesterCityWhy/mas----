# Late Tax Robustness Evaluation Results

This follow-up reruns the most informative late-tax candidates with more evaluation seeds. It checks whether the three-seed grid conclusions are stable.

Setting: `N=10000`, horizon `300`, task `gdp_gini`, seeds `29,31,37,41,43,47,53`.

| ID | Variant | Years | GDP | Final GDP | Welfare | Wealth Gini | Delta GDP | Delta Welfare | Delta Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L14 | late_tax_i+0.012_w-0.020 | 300.0 | 22,736,015.91 | 24,062,459.18 | 40,170,779.51 | 0.4653 | -128,884.13 | 711,068.20 | 0.0023 |
| L0 | reference_cem_policy | 300.0 | 22,864,900.04 | 24,205,692.55 | 39,459,711.30 | 0.4782 | 0.00 | 0.00 | 0.0000 |
| L1 | late_tax_i-0.012_w-0.040 | 300.0 | 22,455,418.20 | 23,721,039.61 | 41,291,591.16 | 0.4434 | -409,481.83 | 1,831,879.85 | -0.0010 |
| L16 | late_tax_i+0.012_w+0.040 | 300.0 | 23,016,897.36 | 24,368,296.42 | 38,336,468.47 | 0.4940 | 151,997.33 | -1,123,242.83 | -0.0062 |

## Takeaways

- Best robust score: `L14` / `late_tax_i+0.012_w-0.020` with score delta `0.0023`.
- Best robust GDP: `L16` / `late_tax_i+0.012_w+0.040` with GDP delta `151,997.33`.
- Best robust welfare: `L1` / `late_tax_i-0.012_w-0.040` with welfare delta `1,831,879.85`.
- Lowest robust wealth Gini: `L1` / `late_tax_i-0.012_w-0.040` with Gini delta `-0.0348`.
- The robustness check should be interpreted as policy analysis. It does not replace the checked-in CEM policy unless a candidate improves the preferred objective clearly and consistently.
