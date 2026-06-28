#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON:-$ROOT/.venv/bin/python}"
PYTHONWARNINGS=ignore "$PYTHON_BIN" -m ha_baseline.harl_mappo evaluate \
  --task "${MAPPO_TASK:-gdp_gini}" \
  --n-households "${MAPPO_N_HOUSEHOLDS:-10}" \
  --episode-length "${MAPPO_EVAL_EPISODE_LENGTH:-300}" \
  --episodes "${MAPPO_EVAL_EPISODES:-3}" \
  --model-dir "${MAPPO_MODEL_DIR:-$ROOT/models/harl_mappo_taxai/run_quick}" \
  --metrics-output "${MAPPO_METRICS_OUTPUT:-$ROOT/results/harl_mappo_model_metrics.csv}"
