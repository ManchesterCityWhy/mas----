#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONWARNINGS=ignore "${PYTHON:-python}" -m ha_baseline.harl_haa2c evaluate \
  --task gdp_gini --n-households 10 --episode-length "${HATRPO_EVAL_LENGTH:-300}" \
  --seed 2 --episodes "${HATRPO_EVAL_EPISODES:-5}" \
  --model-dir "$ROOT/models/harl_haa2c_taxai/run_quick"
