#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="${PYTHON:-python3}"
fi

PACKAGE_NAME="${PACKAGE_NAME:-学号+姓名}" \
"$PYTHON" - <<'PY'
from __future__ import annotations

import hashlib
import os
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
PACKAGE_NAME = os.environ["PACKAGE_NAME"]
OUT = ROOT / "results" / "submission_manifest.txt"
ROOT_COPY = ROOT / "submission_manifest.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def line_for(path: Path) -> str:
    rel = path.relative_to(ROOT).as_posix()
    return f"{sha256(path)}  {path.stat().st_size:>12}  {rel}"


def existing(paths: list[str]) -> list[Path]:
    return [ROOT / p for p in paths if (ROOT / p).exists()]


required = existing(
    [
        "README.md",
        "plan.md",
        "requirements-repro.txt",
        "report/taxai_optimal_tax_report.tex",
        "output/taxai_optimal_tax_report.pdf",
        "demo/demo_recording_script.md",
        "demo/demo_recording.mp4",
        "results/final_metrics.csv",
        "results/group_metrics.csv",
        "results/policy_step_metrics.csv",
        "results/maddpg_metrics.csv",
        "results/enhanced_maddpg_metrics.csv",
        "results/harl_haa2c_metrics.csv",
        "results/harl_haa2c_training_curves.csv",
        "results/training_curves.csv",
        "results/environment.txt",
        "results/commands.txt",
        "results/taxai_version.txt",
        "results/harl_version.txt",
    ]
)

figures = sorted((ROOT / "report" / "figures").glob("*.png"))
scripts = sorted((ROOT / "scripts").glob("*.sh"))
taxai_ext = sorted((ROOT / "taxai_ext").glob("*.py"))
harl_baseline = sorted((ROOT / "ha_baseline").glob("*"))
models = sorted((ROOT / "models").glob("**/*.pt")) + sorted((ROOT / "external" / "TaxAI" / "agents" / "models").glob("**/*.pt"))

pdf_summary = "unavailable"
try:
    from pypdf import PdfReader

    reader = PdfReader(str(ROOT / "output" / "taxai_optimal_tax_report.pdf"))
    author = (reader.metadata or {}).get("/Author", "")
    pdf_summary = f"pages={len(reader.pages)} author={author!r}"
except Exception as exc:
    pdf_summary = f"unavailable: {exc}"

video_summary = "unavailable"
try:
    import imageio.v3 as iio

    meta = iio.immeta(ROOT / "demo" / "demo_recording.mp4")
    video_summary = f"duration={meta.get('duration')} fps={meta.get('fps')} size={meta.get('size')} codec={meta.get('codec')}"
except Exception as exc:
    video_summary = f"unavailable: {exc}"

taxai_version = ""
version_file = ROOT / "results" / "taxai_version.txt"
if version_file.exists():
    taxai_version = version_file.read_text(encoding="utf-8").strip()

lines = [
    "# TaxAI Optimal Tax Submission Manifest",
    f"generated_at={datetime.now().isoformat(timespec='seconds')}",
    f"package_name={PACKAGE_NAME}",
    f"workspace={ROOT}",
    f"report_pdf={pdf_summary}",
    f"demo_video={video_summary}",
    "",
    "## TaxAI source",
    taxai_version,
    "",
    "## Required files",
]
lines.extend(line_for(path) for path in required)
lines.append("")
lines.append("## Figures")
lines.extend(line_for(path) for path in figures)
lines.append("")
lines.append("## Scripts")
lines.extend(line_for(path) for path in scripts)
lines.append("")
lines.append("## Local Python modules")
lines.extend(line_for(path) for path in taxai_ext)
lines.append("")
lines.append("## HARL-HAA2C baseline")
lines.extend(line_for(path) for path in harl_baseline if path.is_file())
lines.append("")
lines.append("## Model checkpoints")
lines.extend(line_for(path) for path in models)
lines.append("")
lines.append("## Notes")
lines.append("This manifest records key local files before zipping. The final zip hash is written after packaging to output/<package>.zip.sha256.")

OUT.parent.mkdir(parents=True, exist_ok=True)
content = "\n".join(lines) + "\n"
OUT.write_text(content, encoding="utf-8")
ROOT_COPY.write_text(content, encoding="utf-8")
print(f"wrote {OUT}")
print(f"wrote {ROOT_COPY}")
PY
