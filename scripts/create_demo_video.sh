#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONWARNINGS=ignore "$ROOT/.venv/bin/python" -m taxai_ext.create_demo_video

