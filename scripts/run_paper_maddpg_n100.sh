#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON:-$ROOT/.venv/bin/python}"

TASK="${MADDPG_TASK:-gdp}"
N_HOUSEHOLDS="${MADDPG_N_HOUSEHOLDS:-100}"
EPOCHS="${MADDPG_EPOCHS:-120}"
EPOCH_LENGTH="${MADDPG_EPOCH_LENGTH:-100}"
ENV_VARIANT="${MADDPG_ENV_VARIANT:-original}"
RUN_NAME="${MADDPG_RUN_NAME:-run_n${N_HOUSEHOLDS}_${TASK}}"
MODEL_DIR="${MADDPG_MODEL_DIR:-$ROOT/models/maddpg_taxai/${RUN_NAME}}"

PYTHONWARNINGS=ignore "$PYTHON_BIN" -m taxai_ext.train_maddpg_reproduction \
  --task "$TASK" \
  --env-variant "$ENV_VARIANT" \
  --n-households "$N_HOUSEHOLDS" \
  --epochs "$EPOCHS" \
  --epoch-length "$EPOCH_LENGTH" \
  --output-dir "$MODEL_DIR"

PYTHONWARNINGS=ignore "$PYTHON_BIN" -m taxai_ext.evaluate_maddpg_model \
  --model-dir "$MODEL_DIR" \
  --task "$TASK" \
  --env-variant "$ENV_VARIANT" \
  --method-name "MADDPG paper-aligned reproduction" \
  --policy-name "maddpg_n${N_HOUSEHOLDS}_${TASK}" \
  --n-households "$N_HOUSEHOLDS" \
  --episodes "${MADDPG_EVAL_EPISODES:-2}" \
  --seeds ${MADDPG_EVAL_SEEDS:-2 3} \
  --noise-rate "${MADDPG_EVAL_NOISE_RATE:-0}" \
  --epsilon "${MADDPG_EVAL_EPSILON:-0}" \
  ${MADDPG_STABILIZE_ACTIONS:+--stabilize-actions} \
  --step-output "${MADDPG_STEP_OUTPUT:-$ROOT/results/maddpg_step_metrics_n${N_HOUSEHOLDS}_${TASK}.csv}" \
  --group-output "${MADDPG_GROUP_OUTPUT:-$ROOT/results/maddpg_group_metrics_n${N_HOUSEHOLDS}_${TASK}.csv}" \
  --summary-output "${MADDPG_SUMMARY_OUTPUT:-$ROOT/results/maddpg_metrics_n${N_HOUSEHOLDS}_${TASK}.csv}"
