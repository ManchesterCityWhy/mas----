#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON:-$ROOT/.venv/bin/python}"
PYTHONWARNINGS=ignore "$PYTHON_BIN" -m ha_baseline.harl_mappo train \
  --task "${MAPPO_TASK:-gdp_gini}" \
  --n-households "${MAPPO_N_HOUSEHOLDS:-10}" \
  --num-env-steps "${MAPPO_STEPS:-6000}" \
  --episode-length "${MAPPO_EPISODE_LENGTH:-100}" \
  --hidden-size "${MAPPO_HIDDEN_SIZE:-64}" \
  --eval-interval "${MAPPO_EVAL_INTERVAL:-2}" \
  --critic-epoch "${MAPPO_CRITIC_EPOCH:-3}" \
  --ppo-epoch "${MAPPO_PPO_EPOCH:-3}" \
  --entropy-coef "${MAPPO_ENTROPY_COEF:-0.01}" \
  --model-dir "${MAPPO_MODEL_DIR:-$ROOT/models/harl_mappo_taxai/run_quick}" \
  --exp-name "${MAPPO_EXP_NAME:-run_quick}" \
  --curve-output "${MAPPO_CURVE_OUTPUT:-$ROOT/results/harl_mappo_model_training_curves.csv}"
