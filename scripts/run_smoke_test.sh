#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/external/TaxAI"
PYTHONWARNINGS=ignore "$ROOT/.venv/bin/python" run_a_game.py

