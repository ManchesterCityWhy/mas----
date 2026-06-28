#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/external/TaxAI"

PYTHONWARNINGS=ignore "$ROOT/.venv/bin/python" main.py \
  --config fast --n_households 10 --alg rule_based --task gdp_gini \
  --seed 2 --hidden_size 64 --q_lr 3e-4 --p_lr 3e-4 --batch_size 32

PYTHONWARNINGS=ignore "$ROOT/.venv/bin/python" main.py \
  --config fast --n_households 10 --alg maddpg --task gdp_gini \
  --seed 2 --hidden_size 64 --q_lr 3e-4 --p_lr 3e-4 --batch_size 32

