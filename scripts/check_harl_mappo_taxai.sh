#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON:-$ROOT/.venv/bin/python}"
PYTHONWARNINGS=ignore "$PYTHON_BIN" -m ha_baseline.harl_mappo shape-check
