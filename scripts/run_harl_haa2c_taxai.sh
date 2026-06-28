#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONWARNINGS=ignore "${PYTHON:-python}" -m ha_baseline.harl_haa2c train \
  --task gdp_gini --n-households 10 --episode-length 300 --seed 2 \
  --num-env-steps "${HATRPO_STEPS:-72000}" --hidden-size 128 --eval-interval 5 \
  --critic-epoch 5 --critic-lr 0.0003 --kl-threshold "${HATRPO_KL:-0.005}" \
  --std-x-coef 0.6 --std-y-coef 0.3 --action-smoothing 0.75 --gdp-bonus-scale 0.35 --household-gdp-bonus-share 0.5
