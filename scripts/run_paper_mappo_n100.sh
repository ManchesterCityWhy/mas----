#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export MAPPO_TASK="${MAPPO_TASK:-social_welfare}"
export MAPPO_N_HOUSEHOLDS="${MAPPO_N_HOUSEHOLDS:-100}"
export MAPPO_STEPS="${MAPPO_STEPS:-20000}"
export MAPPO_EPISODE_LENGTH="${MAPPO_EPISODE_LENGTH:-100}"
export MAPPO_EVAL_EPISODE_LENGTH="${MAPPO_EVAL_EPISODE_LENGTH:-300}"
export MAPPO_EVAL_EPISODES="${MAPPO_EVAL_EPISODES:-2}"
export MAPPO_MODEL_DIR="${MAPPO_MODEL_DIR:-$ROOT/models/harl_mappo_taxai/run_n100_${MAPPO_TASK}}"
export MAPPO_EXP_NAME="${MAPPO_EXP_NAME:-run_n100_${MAPPO_TASK}}"
export MAPPO_CURVE_OUTPUT="${MAPPO_CURVE_OUTPUT:-$ROOT/results/harl_mappo_model_training_curves_n100_${MAPPO_TASK}.csv}"
export MAPPO_METRICS_OUTPUT="${MAPPO_METRICS_OUTPUT:-$ROOT/results/harl_mappo_model_metrics_n100_${MAPPO_TASK}.csv}"
export MAPPO_FIGURE_OUTPUT="${MAPPO_FIGURE_OUTPUT:-$ROOT/report/figures/harl_mappo_model_training_curves_n100_${MAPPO_TASK}.png}"

./scripts/run_harl_mappo_taxai.sh
./scripts/evaluate_harl_mappo_taxai.sh
./scripts/summarize_harl_mappo.sh
