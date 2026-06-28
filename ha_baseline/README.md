# HARL TaxAI baselines

This folder contains lightweight HARL-HATRPO and HARL-MAPPO reproductions for the
TaxAI optimal-tax assignment. It is intentionally separate from `taxai_ext/`,
which contains the earlier MADDPG and enhanced-observation experiments.

Default HATRPO setting:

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

MAPPO reproduction:

- algorithm: `mappo`
- task: `gdp_gini`
- households: `10`
- training episode length: `100`
- evaluation episode length: `300`
- training steps: `12000`
- hidden size: `64`
- eval episodes: `3`
- device: CPU

Commands:

```bash
./scripts/check_harl_mappo_taxai.sh
MAPPO_STEPS=12000 ./scripts/run_harl_mappo_taxai.sh
./scripts/evaluate_harl_mappo_taxai.sh
./scripts/summarize_harl_mappo.sh
```

MAPPO outputs:

- `models/harl_mappo_taxai/run_quick/`
- `results/harl_mappo_model_metrics.csv`
- `results/harl_mappo_model_training_curves.csv`
- `report/figures/harl_mappo_model_training_curves.png`

Outputs:

- `models/harl_haa2c_taxai/run_quick/`
- `results/harl_hatrpo_metrics.csv`
- `results/harl_hatrpo_training_curves.csv`
- `report/figures/harl_hatrpo_training_curves.png`

Notes: these runs use a stable TaxAI wrapper with log-compressed observations,
bounded/smoothed actions, reward scaling, and GDP bonus shaping. HATRPO uses
trust-region updates; MAPPO uses clipped PPO-style updates. They are no longer
pure unmodified TaxAI baselines.
