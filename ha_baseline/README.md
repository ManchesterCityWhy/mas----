# HARL-HATRPO TaxAI baseline

This folder contains the lightweight HARL-HATRPO reproduction added for the
TaxAI optimal-tax assignment. It is intentionally separate from `taxai_ext/`,
which contains the earlier MADDPG and enhanced-observation experiments.

Default quick setting:

- algorithm: `hatrpo`
- task: `gdp_gini`
- households: `10`
- training episode length: `300`
- evaluation episode length: `300`
- training steps: `72000`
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
- `results/harl_hatrpo_metrics.csv`
- `results/harl_hatrpo_training_curves.csv`
- `report/figures/harl_hatrpo_training_curves.png`

Notes: this run uses a stable TaxAI wrapper with log-compressed observations, bounded/smoothed actions, reward scaling, GDP bonus shaping, and HATRPO trust-region updates. It is no longer a pure unmodified TaxAI baseline.
