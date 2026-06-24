#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONWARNINGS=ignore "${PYTHON:-python}" -m ha_baseline.harl_haa2c train \
  --task gdp_gini --n-households 10 --episode-length 300 --seed 2 \
  --num-env-steps "${HAA2C_STEPS:-20000}" --hidden-size 128 --eval-interval 10
