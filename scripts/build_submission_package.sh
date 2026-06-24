#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PACKAGE_NAME="${PACKAGE_NAME:-学号+姓名}"
STAGING="$ROOT/output/submission_package/$PACKAGE_NAME"
ZIP_PATH="$ROOT/output/$PACKAGE_NAME.zip"
PYTHON="${PYTHON:-python3}"

rm -rf "$STAGING" "$ZIP_PATH"
mkdir -p "$STAGING"

PACKAGE_NAME="$PACKAGE_NAME" ./scripts/make_submission_manifest.sh

cp README.md plan.md requirements-repro.txt submission_manifest.txt "$STAGING/"

mkdir -p "$STAGING/report/figures"
cp output/taxai_optimal_tax_report.pdf "$STAGING/report/"
cp report/taxai_optimal_tax_report.tex "$STAGING/report/"
cp report/icml2022.sty report/icml2022.bst report/fancyhdr.sty report/algorithm.sty report/algorithmic.sty "$STAGING/report/"
cp report/figures/*.png "$STAGING/report/figures/"

mkdir -p "$STAGING/demo"
cp demo/demo_recording_script.md demo/demo_recording.mp4 "$STAGING/demo/"
if [ -f demo/demo_walkthrough_transcript.txt ]; then
  cp demo/demo_walkthrough_transcript.txt "$STAGING/demo/"
fi

mkdir -p "$STAGING/results" "$STAGING/reproducibility"
cp results/*.csv results/*.txt "$STAGING/results/"
cp results/environment.txt results/commands.txt results/taxai_version.txt requirements-repro.txt "$STAGING/reproducibility/"

mkdir -p "$STAGING/scripts" "$STAGING/taxai_ext" "$STAGING/ha_baseline"
cp scripts/*.sh "$STAGING/scripts/"
cp taxai_ext/*.py "$STAGING/taxai_ext/"
cp ha_baseline/*.py ha_baseline/*.md "$STAGING/ha_baseline/"

if [ -d models ]; then
  mkdir -p "$STAGING/models"
  rsync -a --exclude='__pycache__' models/ "$STAGING/models/"
fi

mkdir -p "$STAGING/external"
rsync -a \
  --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='wandb' \
  external/TaxAI "$STAGING/external/"

rsync -a \
  --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='results' \
  --exclude='wandb' \
  external/HARL "$STAGING/external/"

PACKAGE_NAME="$PACKAGE_NAME" ZIP_PATH="$ZIP_PATH" STAGING_ROOT="$ROOT/output/submission_package" "$PYTHON" - <<'PY'
import os
import zipfile
from pathlib import Path

package_name = os.environ["PACKAGE_NAME"]
zip_path = Path(os.environ["ZIP_PATH"])
staging_root = Path(os.environ["STAGING_ROOT"])
source = staging_root / package_name

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for path in sorted(source.rglob("*")):
        arcname = Path(package_name) / path.relative_to(source)
        if path.is_dir():
            continue
        zf.write(path, arcname.as_posix())

with zipfile.ZipFile(zip_path) as zf:
    bad_flags = [info.filename for info in zf.infolist() if any(ord(ch) > 127 for ch in info.filename) and not (info.flag_bits & 0x800)]
    if bad_flags:
        raise SystemExit(f"non-UTF-8 zip entries: {bad_flags[:5]}")

print(f"wrote {zip_path}")
PY

ZIP_PATH="$ZIP_PATH" "$PYTHON" - <<'PY'
import hashlib
import os
from pathlib import Path

zip_path = Path(os.environ["ZIP_PATH"])
digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
sidecar = zip_path.with_suffix(zip_path.suffix + ".sha256")
sidecar.write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
print(f"wrote {sidecar}")
PY
