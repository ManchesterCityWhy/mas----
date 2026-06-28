#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHONWARNINGS=ignore "$ROOT/.venv/bin/python" -m taxai_ext.evaluation \
  --config fast --n-households 10 --task gdp_gini --episodes 4 --seeds 2 3 5

find_latest_model_dir() {
  local base="$1"
  find "$base" -maxdepth 1 -type d -name 'run*' 2>/dev/null | sort -V | while read -r candidate; do
    [[ -f "$candidate/agent_0.pt" && -f "$candidate/agent_1.pt" && \
       -f "$candidate/agent_2.pt" && -f "$candidate/agent_3.pt" ]] && echo "$candidate"
  done | tail -n 1
}

MADDPG_BASE="$ROOT/external/TaxAI/agents/models/maddpg/10"
MADDPG_MODEL_DIR="${MADDPG_MODEL_DIR:-$(find_latest_model_dir "$MADDPG_BASE")}"

if [[ -n "$MADDPG_MODEL_DIR" && -f "$MADDPG_MODEL_DIR/agent_0.pt" && \
      -f "$MADDPG_MODEL_DIR/agent_1.pt" && -f "$MADDPG_MODEL_DIR/agent_2.pt" && \
      -f "$MADDPG_MODEL_DIR/agent_3.pt" ]]; then
  echo "Using original MADDPG model dir: $MADDPG_MODEL_DIR"
  PYTHONWARNINGS=ignore "$ROOT/.venv/bin/python" -m taxai_ext.evaluate_maddpg_model \
    --model-dir "$MADDPG_MODEL_DIR" \
    --config fast --n-households 10 --task gdp_gini --episodes 4 --seeds 2 3 5
else
  echo "Missing original MADDPG model files. Run ./scripts/run_fast_baselines.sh first." >&2
  exit 1
fi

if [[ -f "$ROOT/models/enhanced_maddpg/run_stable/agent_0.pt" && \
      -f "$ROOT/models/enhanced_maddpg/run_stable/agent_1.pt" && \
      -f "$ROOT/models/enhanced_maddpg/run_stable/agent_2.pt" && \
      -f "$ROOT/models/enhanced_maddpg/run_stable/agent_3.pt" ]]; then
  PYTHONWARNINGS=ignore "$ROOT/.venv/bin/python" -m taxai_ext.evaluate_maddpg_model \
    --model-dir "$ROOT/models/enhanced_maddpg/run_stable" \
    --config fast --n-households 10 --task gdp_gini --episodes 4 --seeds 2 3 5 \
    --env-variant enhanced_obs \
    --method-name "Enhanced-observation MADDPG" \
    --policy-name enhanced_maddpg_model \
    --step-output "$ROOT/results/enhanced_maddpg_step_metrics.csv" \
    --summary-output "$ROOT/results/enhanced_maddpg_metrics.csv"
else
  echo "Missing enhanced MADDPG model files. Run ./scripts/run_enhanced_maddpg.sh first." >&2
  exit 1
fi
