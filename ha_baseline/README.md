# HARL-HAA2C TaxAI baseline

This folder contains the lightweight HARL-HAA2C reproduction added for the
TaxAI optimal-tax assignment. It is intentionally separate from `taxai_ext/`,
which contains the earlier MADDPG and enhanced-observation experiments.

Default quick setting:

- algorithm: `haa2c`
- task: `gdp_gini`
- households: `10`
- episode length: `300`
- training steps: `20000`
- hidden size: `128`
- eval episodes: `5`
- device: CPU

Commands:

```bash
./scripts/check_harl_taxai_wrapper.sh
./scripts/run_harl_haa2c_taxai.sh
./scripts/evaluate_harl_haa2c_taxai.sh
./scripts/summarize_harl_haa2c.sh
```

Outputs:

- `models/harl_haa2c_taxai/run_quick/`
- `results/harl_haa2c_metrics.csv`
- `results/harl_haa2c_training_curves.csv`
- `report/figures/harl_haa2c_training_curves.png`
