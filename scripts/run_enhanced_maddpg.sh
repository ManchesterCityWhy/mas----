#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONWARNINGS=ignore "$ROOT/.venv/bin/python" -m taxai_ext.train_enhanced_maddpg \
  --config fast --n-households 10 --task gdp_gini --seed 2 \
  --epochs 5 --epoch-length 60 --output-dir "$ROOT/models/enhanced_maddpg/run_stable"
