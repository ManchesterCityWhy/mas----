#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONWARNINGS=ignore "${PYTHON:-python}" -m ha_baseline.harl_haa2c train \
  --task gdp_gini --n-households 10 --episode-length 100 --seed 2 \
  --num-env-steps "${HAA2C_STEPS:-1000}" --hidden-size 64 --eval-interval 10
