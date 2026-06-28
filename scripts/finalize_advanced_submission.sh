#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PACKAGE_NAME="${PACKAGE_NAME:-2400013183+陈誉健}"
FINAL_ZIP="$ROOT/output/${PACKAGE_NAME}.zip"

python3 scripts/summarize_stackelberg_results.py
python3 scripts/summarize_baseline_reproduction.py
python3 scripts/make_baseline_figures.py
python3 scripts/make_stackelberg_figures.py
python3 scripts/make_paper_reproduction_gap.py
python3 scripts/build_advanced_report.py

mkdir -p demo
mkdir -p tmp
TRANSCRIPT_TMP="$(mktemp "$ROOT/tmp/advanced_demo_walkthrough.XXXXXX.txt")"
./scripts/run_advanced_walkthrough.sh > "$TRANSCRIPT_TMP" 2>&1
mv "$TRANSCRIPT_TMP" demo/advanced_demo_walkthrough_transcript.txt

python3 scripts/build_advanced_package.py
python3 scripts/verify_baseline_reproduction.py
python3 scripts/verify_advanced_assets.py

cp output/advanced_stackelberg_submission.zip "$FINAL_ZIP"

python3 - <<PY
import zipfile
from pathlib import Path

path = Path("$FINAL_ZIP")
with zipfile.ZipFile(path) as zf:
    bad = zf.testzip()
    if bad:
        raise SystemExit(f"Bad zip member: {bad}")
    print(f"final_package={path}")
    print(f"size_bytes={path.stat().st_size}")
    print(f"files={len(zf.namelist())}")
PY
