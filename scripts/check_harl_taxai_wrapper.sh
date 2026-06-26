#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONWARNINGS=ignore "${PYTHON:-python}" -m ha_baseline.harl_haa2c shape-check \
  --task gdp_gini --n-households 10 --episode-length 100 --seed 2
