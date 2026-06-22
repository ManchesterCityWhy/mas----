#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="${PYTHON:-python3}"
fi

bash -n "$ROOT"/scripts/*.sh

PACKAGE_NAME="${PACKAGE_NAME:-学号+姓名}" \
EXPECT_FINAL="${EXPECT_FINAL:-0}" \
STUDENT_NAME="${STUDENT_NAME:-}" \
STUDENT_ID="${STUDENT_ID:-}" \
STUDENT_GROUP="${STUDENT_GROUP:-}" \
MIN_DEMO_SECONDS="${MIN_DEMO_SECONDS:-300}" \
"$PYTHON" - <<'PY'
from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import imageio.v3 as iio
from PIL import Image, ImageDraw
from pypdf import PdfReader

ROOT = Path.cwd()
PACKAGE_NAME = os.environ["PACKAGE_NAME"]
EXPECT_FINAL = os.environ["EXPECT_FINAL"] == "1"
STUDENT_NAME = os.environ["STUDENT_NAME"]
STUDENT_ID = os.environ["STUDENT_ID"]
STUDENT_GROUP = os.environ["STUDENT_GROUP"]
MIN_DEMO_SECONDS = float(os.environ["MIN_DEMO_SECONDS"])
SKIP_DEMO_TRANSCRIPT_CHECK = os.environ.get("SKIP_DEMO_TRANSCRIPT_CHECK", "0") == "1"


def compact_text(value: object) -> str:
    return "".join(str(value).split())


def ok(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"OK {name}: {detail}")


def read_pdf_text(path: Path) -> tuple[PdfReader, str]:
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return reader, text


def render_contact_sheet(pdf_path: Path, out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    page_paths: list[Path] = []
    gs = shutil.which("gs")
    if gs:
        pattern = out_dir / "report-%02d.png"
        try:
            subprocess.run(
                [
                    gs,
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-sDEVICE=png16m",
                    "-r120",
                    f"-sOutputFile={pattern}",
                    str(pdf_path),
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            page_paths = sorted(out_dir.glob("report-*.png"))
            print("render_contact_sheet_engine: ghostscript")
        except Exception as exc:
            print(f"WARN ghostscript render failed, falling back to PyMuPDF: {exc}")

    if not page_paths:
        try:
            import fitz
        except Exception as exc:
            print(f"WARN render_contact_sheet skipped: {exc}")
            return
        doc = fitz.open(str(pdf_path))
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2), alpha=False)
            page_path = out_dir / f"report-{i:02d}.png"
            pix.save(page_path)
            page_paths.append(page_path)
        print("render_contact_sheet_engine: pymupdf")

    thumbs: list[Image.Image] = []
    for i, page_path in enumerate(page_paths, start=1):
        im = Image.open(page_path).convert("RGB")
        extrema = im.convert("L").getextrema()
        ok(f"render_page_{i:02d}_nonblank", extrema != (255, 255), f"extrema={extrema}")
        im.thumbnail((260, 360))
        canvas = Image.new("RGB", (280, 400), "white")
        canvas.paste(im, ((280 - im.width) // 2, 24))
        ImageDraw.Draw(canvas).text((10, 6), f"page {i}", fill=(0, 0, 0))
        thumbs.append(canvas)

    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 280, rows * 400), (235, 235, 235))
    for idx, im in enumerate(thumbs):
        sheet.paste(im, ((idx % cols) * 280, (idx // cols) * 400))
    sheet.save(out_dir / "contact_sheet.png")
    print(f"wrote {out_dir / 'contact_sheet.png'}")


pdf_path = ROOT / "output" / "taxai_optimal_tax_report.pdf"
tex_path = ROOT / "report" / "taxai_optimal_tax_report.tex"
zip_path = ROOT / "output" / f"{PACKAGE_NAME}.zip"
zip_hash_path = ROOT / "output" / f"{PACKAGE_NAME}.zip.sha256"
video_path = ROOT / "demo" / "demo_recording.mp4"
demo_transcript_path = ROOT / "demo" / "demo_walkthrough_transcript.txt"

ok("report_pdf_exists", pdf_path.exists(), str(pdf_path))
ok("report_tex_exists", tex_path.exists(), str(tex_path))
reader, pdf_text = read_pdf_text(pdf_path)
pdf_text_compact = "".join(pdf_text.split())
ok("report_pages", len(reader.pages) >= 3, f"{len(reader.pages)} pages")

for label, forbidden in [
    ("pdf_absent_forbidden_01", "TO" + "DO"),
    ("pdf_absent_forbidden_02", "待" + "填写"),
    ("pdf_absent_forbidden_03", "填" + "入"),
    ("pdf_absent_forbidden_04", "填" + "值"),
    ("pdf_absent_forbidden_05", "本实验" + "计划"),
    ("pdf_absent_forbidden_06", "最终报告" + "可"),
]:
    ok(label, forbidden not in pdf_text, "not found")

for required in [
    "TaxAI",
    "MADDPG",
    "rule-based",
    "训练过程",
    "核心代码",
    "实验结果",
    "有趣现象",
    "参考文献",
    "Stackelberg",
    "TaxAI 最优税收设计任务",
]:
    ok(f"pdf_has_{required}", required in pdf_text, "found")

metadata = reader.metadata or {}
author = metadata.get("/Author", "")
author_text = str(author)
author_text_compact = compact_text(author_text)
tex = tex_path.read_text(encoding="utf-8")
finalize_match = re.search(r"% FINALIZE_STUDENT_INFO_BEGIN.*?% FINALIZE_STUDENT_INFO_END", tex, flags=re.S)
ok("tex_has_finalize_block", finalize_match is not None, "found")
finalize_block = finalize_match.group(0) if finalize_match else ""
tex_compact = compact_text(tex)

if EXPECT_FINAL:
    ok("student_name_provided", bool(STUDENT_NAME), "env STUDENT_NAME")
    ok("student_id_provided", bool(STUDENT_ID), "env STUDENT_ID")
    if STUDENT_GROUP:
        ok("student_group_provided", True, "env STUDENT_GROUP")
    else:
        ok("student_group_optional", True, "not required by assignment PDF")
    ok("package_name_not_placeholder", PACKAGE_NAME != "学号+姓名", PACKAGE_NAME)
    identity_values = [(STUDENT_NAME, "name"), (STUDENT_ID, "id")]
    if STUDENT_GROUP:
        identity_values.append((STUDENT_GROUP, "group"))
    for value, label in identity_values:
        compact_value = compact_text(value)
        ok(f"pdf_has_student_{label}", value in pdf_text or compact_value in pdf_text_compact, value)
        ok(f"tex_has_student_{label}", value in tex or compact_value in tex_compact, value)
    ok("tex_identity_block_no_rules", r"\rule{" not in finalize_block, "final values")
    ok("pdf_author_not_anonymous", "Anonymous" not in author_text, author_text)
    ok("pdf_author_has_name", STUDENT_NAME in author_text or compact_text(STUDENT_NAME) in author_text_compact, author_text)
    ok("pdf_author_has_id", STUDENT_ID in author_text or compact_text(STUDENT_ID) in author_text_compact, author_text)
else:
    ok("draft_identity_fields_present", all(v in pdf_text for v in ["姓名：", "学号："]), "draft mode")

ok("tex_uses_icml2022", r"\usepackage[accepted]{icml2022}" in tex, "found")
for style_file in ["icml2022.sty", "icml2022.bst", "fancyhdr.sty", "algorithm.sty", "algorithmic.sty"]:
    ok("report_style_file_exists", (ROOT / "report" / style_file).exists(), style_file)

for figure in [
    "environment_structure.png",
    "training_curves.png",
    "fairness_efficiency.png",
    "tax_rate_trajectories.png",
    "household_group_behavior.png",
    "final_metrics_table.png",
]:
    path = ROOT / "report" / "figures" / figure
    ok("figure_exists", path.exists() and path.stat().st_size > 1000, f"{figure} {path.stat().st_size if path.exists() else 0} bytes")

final_metrics = ROOT / "results" / "final_metrics.csv"
ok("final_metrics_exists", final_metrics.exists(), str(final_metrics))
with final_metrics.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
ok("final_metrics_policy_count", len(rows) >= 7, f"{len(rows)} policies")
for col in ["policy", "years", "average_social_welfare", "per_capita_gdp", "wealth_gini", "income_gini", "GDP", "welfare", "Gini", "tax", "labor", "consumption", "saving"]:
    ok("final_metrics_column", col in rows[0], col)

for required_file in [
    "requirements-repro.txt",
    "results/environment.txt",
    "results/commands.txt",
    "results/taxai_version.txt",
    "results/submission_manifest.txt",
    "submission_manifest.txt",
    "models/enhanced_maddpg/run_stable/setting.txt",
    "external/TaxAI/cfg/fast.yaml",
    "scripts/finalize_submission.sh",
    "scripts/run_demo_walkthrough.sh",
]:
    path = ROOT / required_file
    ok("repro_file_exists", path.exists() and path.stat().st_size > 0, required_file)

for model in [
    "external/TaxAI/agents/models/maddpg/10/run1/agent_0.pt",
    "external/TaxAI/agents/models/maddpg/10/run1/agent_1.pt",
    "external/TaxAI/agents/models/maddpg/10/run1/agent_2.pt",
    "external/TaxAI/agents/models/maddpg/10/run1/agent_3.pt",
    "models/enhanced_maddpg/run_stable/agent_0.pt",
    "models/enhanced_maddpg/run_stable/agent_1.pt",
    "models/enhanced_maddpg/run_stable/agent_2.pt",
    "models/enhanced_maddpg/run_stable/agent_3.pt",
]:
    path = ROOT / model
    ok("model_exists", path.exists() and path.stat().st_size > 1000, model)

ok("demo_video_exists", video_path.exists() and video_path.stat().st_size > 100000, f"{video_path.stat().st_size if video_path.exists() else 0} bytes")
video_meta = iio.immeta(video_path)
ok("demo_video_duration", float(video_meta.get("duration", 0)) >= MIN_DEMO_SECONDS, str(video_meta))
ok("demo_video_resolution", tuple(video_meta.get("size", ())) == (1280, 720), str(video_meta.get("size")))
ok("demo_script_exists", (ROOT / "demo" / "demo_recording_script.md").exists(), "demo script")
if SKIP_DEMO_TRANSCRIPT_CHECK:
    print("SKIP demo_walkthrough_transcript_check: internal walkthrough verification")
else:
    ok("demo_walkthrough_transcript_exists", demo_transcript_path.exists() and demo_transcript_path.stat().st_size > 1000, "demo walkthrough transcript")
    demo_transcript = demo_transcript_path.read_text(encoding="utf-8")
    for required in ["Start TaxAI Environment", "Saved Models And Final Metrics", "report pages: 7", "demo video: 360.0s", "VERIFY_SUBMISSION_PASSED"]:
        ok("demo_walkthrough_transcript_has", required in demo_transcript, required)
    if EXPECT_FINAL:
        ok("demo_walkthrough_transcript_not_anonymous", "Anonymous Submission" not in demo_transcript, "no anonymous author")
        ok("demo_walkthrough_transcript_has_name", STUDENT_NAME in demo_transcript or compact_text(STUDENT_NAME) in compact_text(demo_transcript), STUDENT_NAME)
        ok("demo_walkthrough_transcript_has_id", STUDENT_ID in demo_transcript or compact_text(STUDENT_ID) in compact_text(demo_transcript), STUDENT_ID)

ok("zip_exists", zip_path.exists() and zip_path.stat().st_size > 1000000, str(zip_path))
ok("zip_hash_sidecar_exists", zip_hash_path.exists() and zip_hash_path.stat().st_size > 0, str(zip_hash_path))
recorded_hash = zip_hash_path.read_text(encoding="utf-8").split()[0]
actual_hash = hashlib.sha256(zip_path.read_bytes()).hexdigest()
ok("zip_hash_sidecar_matches", recorded_hash == actual_hash, actual_hash[:12])
with zipfile.ZipFile(zip_path) as zf:
    ok("zip_testzip", zf.testzip() is None, "no corrupt entries")
    infos = zf.infolist()
    names = {info.filename for info in infos}
    roots = {info.filename.split("/")[0] for info in infos}
    ok("zip_single_root", roots == {PACKAGE_NAME}, str(roots))
    bad_utf = [info.filename for info in infos if any(ord(ch) > 127 for ch in info.filename) and not (info.flag_bits & 0x800)]
    ok("zip_utf8_flags", not bad_utf, f"bad={len(bad_utf)}")
    forbidden_parts = ["/.git/", "/.venv/", "/tmp/", "__pycache__/", ".pyc"]
    polluted = [name for name in names if any(part in name for part in forbidden_parts)]
    ok("zip_no_cache_or_env", not polluted, f"polluted={polluted[:5]}")
    for required in [
        f"{PACKAGE_NAME}/README.md",
        f"{PACKAGE_NAME}/plan.md",
        f"{PACKAGE_NAME}/requirements-repro.txt",
        f"{PACKAGE_NAME}/submission_manifest.txt",
        f"{PACKAGE_NAME}/report/taxai_optimal_tax_report.pdf",
        f"{PACKAGE_NAME}/report/taxai_optimal_tax_report.tex",
        f"{PACKAGE_NAME}/report/icml2022.sty",
        f"{PACKAGE_NAME}/report/figures/environment_structure.png",
        f"{PACKAGE_NAME}/demo/demo_recording.mp4",
        f"{PACKAGE_NAME}/demo/demo_recording_script.md",
        f"{PACKAGE_NAME}/demo/demo_walkthrough_transcript.txt",
        f"{PACKAGE_NAME}/results/final_metrics.csv",
        f"{PACKAGE_NAME}/results/submission_manifest.txt",
        f"{PACKAGE_NAME}/reproducibility/taxai_version.txt",
        f"{PACKAGE_NAME}/scripts/finalize_submission.sh",
        f"{PACKAGE_NAME}/scripts/run_demo_walkthrough.sh",
        f"{PACKAGE_NAME}/taxai_ext/evaluation.py",
        f"{PACKAGE_NAME}/external/TaxAI/main.py",
        f"{PACKAGE_NAME}/models/enhanced_maddpg/run_stable/setting.txt",
    ]:
        ok("zip_contains", required in names, required)
    packaged_pdf = zf.read(f"{PACKAGE_NAME}/report/taxai_optimal_tax_report.pdf")
    local_pdf_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    packaged_pdf_hash = hashlib.sha256(packaged_pdf).hexdigest()
    ok("zip_pdf_matches_output_pdf", packaged_pdf_hash == local_pdf_hash, local_pdf_hash[:12])

try:
    import torch
except Exception as exc:
    print(f"WARN torch model load skipped: {exc}")
else:
    for model in [
        "external/TaxAI/agents/models/maddpg/10/run1/agent_0.pt",
        "external/TaxAI/agents/models/maddpg/10/run1/agent_1.pt",
        "external/TaxAI/agents/models/maddpg/10/run1/agent_2.pt",
        "external/TaxAI/agents/models/maddpg/10/run1/agent_3.pt",
        "models/enhanced_maddpg/run_stable/agent_0.pt",
        "models/enhanced_maddpg/run_stable/agent_1.pt",
        "models/enhanced_maddpg/run_stable/agent_2.pt",
        "models/enhanced_maddpg/run_stable/agent_3.pt",
    ]:
        state = torch.load(ROOT / model, map_location="cpu")
        ok("torch_model_loads", bool(state), model)

render_contact_sheet(pdf_path, ROOT / "tmp" / "verify_submission_render")
print("VERIFY_SUBMISSION_PASSED")
PY
