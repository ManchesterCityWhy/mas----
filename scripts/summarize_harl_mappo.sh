#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON:-$ROOT/.venv/bin/python}"
PYTHONWARNINGS=ignore "$PYTHON_BIN" -m ha_baseline.harl_mappo summarize \
  --curve-output "${MAPPO_CURVE_OUTPUT:-$ROOT/results/harl_mappo_model_training_curves.csv}" \
  --figure-output "${MAPPO_FIGURE_OUTPUT:-$ROOT/report/figures/harl_mappo_model_training_curves.png}"
