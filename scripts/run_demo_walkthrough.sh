#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="${PYTHON:-python3}"
fi

section() {
  printf '\n========== %s ==========\n' "$1"
}

run() {
  printf '+ %s\n' "$*"
  "$@"
}

section "Workspace"
pwd
run "$PYTHON" --version
find external/TaxAI taxai_ext scripts -maxdepth 2 -path '*/.git/*' -prune -o -type f -print | sort | sed -n '1,80p'

section "Start TaxAI Environment"
./scripts/run_smoke_test.sh

section "Saved Models And Final Metrics"
"$PYTHON" - <<'PY'
from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "external" / "TaxAI"))

import imageio.v3 as iio
import pandas as pd
from pypdf import PdfReader
import torch

df = pd.read_csv(ROOT / "results" / "final_metrics.csv")
show = df[["policy", "years", "average_social_welfare", "per_capita_gdp", "wealth_gini", "tax"]].copy()
print(show.to_string(index=False, formatters={
    "years": "{:.2f}".format,
    "average_social_welfare": "{:.2f}".format,
    "per_capita_gdp": "{:.2f}".format,
    "wealth_gini": "{:.3f}".format,
    "tax": "{:.3f}".format,
}))

models = [
    "external/TaxAI/agents/models/maddpg/10/run1/agent_0.pt",
    "external/TaxAI/agents/models/maddpg/10/run1/agent_1.pt",
    "external/TaxAI/agents/models/maddpg/10/run1/agent_2.pt",
    "external/TaxAI/agents/models/maddpg/10/run1/agent_3.pt",
    "models/enhanced_maddpg/run_stable/agent_0.pt",
    "models/enhanced_maddpg/run_stable/agent_1.pt",
    "models/enhanced_maddpg/run_stable/agent_2.pt",
    "models/enhanced_maddpg/run_stable/agent_3.pt",
]
for rel in models:
    state = torch.load(ROOT / rel, map_location="cpu")
    print(f"loaded {rel}: {len(state)} top-level entries")

reader = PdfReader(str(ROOT / "output" / "taxai_optimal_tax_report.pdf"))
print(f"report pages: {len(reader.pages)}")
print(f"report author: {reader.metadata.get('/Author', '')}")

video_meta = iio.immeta(ROOT / "demo" / "demo_recording.mp4")
print(f"demo video: {video_meta.get('duration')}s, {video_meta.get('size')}, {video_meta.get('codec')}")
PY

section "Figures"
find report/figures -maxdepth 1 -type f -name '*.png' | sort

section "Submission Integrity Check"
if [[ -n "${STUDENT_NAME:-}" && -n "${STUDENT_ID:-}" && -n "${STUDENT_GROUP:-}" ]]; then
  PACKAGE_NAME="${PACKAGE_NAME:-${STUDENT_ID}+${STUDENT_NAME}}" \
  EXPECT_FINAL=1 \
  STUDENT_NAME="$STUDENT_NAME" \
  STUDENT_ID="$STUDENT_ID" \
  STUDENT_GROUP="$STUDENT_GROUP" \
  SKIP_DEMO_TRANSCRIPT_CHECK=1 \
  ./scripts/verify_submission.sh
else
  SKIP_DEMO_TRANSCRIPT_CHECK=1 ./scripts/verify_submission.sh
fi

section "Final Identity Command"
DISPLAY_NAME="${STUDENT_NAME:-陈誉健 王恒毅 黄乐天}"
DISPLAY_ID="${STUDENT_ID:-2400013183}"
DISPLAY_PACKAGE="${PACKAGE_NAME:-2400013183+陈誉健}"
cat <<EOF
Final submission command used for this package:
  STUDENT_NAME="$DISPLAY_NAME" STUDENT_ID="$DISPLAY_ID" PACKAGE_NAME="$DISPLAY_PACKAGE" ./scripts/finalize_submission.sh

The finalizer writes the report identity, rebuilds figures/report/demo/package,
then runs EXPECT_FINAL=1 verification automatically.
EOF
