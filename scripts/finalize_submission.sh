#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
REPORT_TEX="${REPORT_TEX:-$ROOT/report/taxai_optimal_tax_report.tex}"
STUDENT_NAME="${STUDENT_NAME:-${NAME:-}}"
STUDENT_ID="${STUDENT_ID:-${ID:-}}"
STUDENT_GROUP="${STUDENT_GROUP:-${GROUP:-}}"

if [[ -z "$STUDENT_NAME" || -z "$STUDENT_ID" ]]; then
  cat >&2 <<'EOF'
Missing identity fields.

Usage:
  STUDENT_NAME="姓名" STUDENT_ID="学号" ./scripts/finalize_submission.sh

Optional:
  STUDENT_GROUP="小组"        Optional report group label.
  PACKAGE_NAME="学号+姓名"      Override output zip/root directory name.
  FINALIZE_SKIP_BUILD=1        Only update the TeX identity block.
  REPORT_TEX=/path/file.tex    Patch a copy for testing.
EOF
  exit 2
fi

PACKAGE_NAME="${PACKAGE_NAME:-${STUDENT_ID}+${STUDENT_NAME}}"

STUDENT_NAME="$STUDENT_NAME" \
STUDENT_ID="$STUDENT_ID" \
STUDENT_GROUP="$STUDENT_GROUP" \
PACKAGE_NAME="$PACKAGE_NAME" \
REPORT_TEX="$REPORT_TEX" \
"$PYTHON" - <<'PY'
import os
import re
from pathlib import Path

report = Path(os.environ["REPORT_TEX"])
name = os.environ["STUDENT_NAME"]
student_id = os.environ["STUDENT_ID"]
group = os.environ["STUDENT_GROUP"]
package_name = os.environ["PACKAGE_NAME"]

def tex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "#": r"\#",
        "$": r"\$",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "^": r"\^{}",
        "~": r"\~{}",
    }
    return "".join(replacements.get(ch, ch) for ch in value)

group_line = r"\quad 小组：" + tex_escape(group) if group else ""

block = "\n".join(
    [
        "% FINALIZE_STUDENT_INFO_BEGIN",
        rf"\newcommand{{\StudentNameDisplay}}{{{tex_escape(name)}}}",
        rf"\newcommand{{\StudentIdDisplay}}{{{tex_escape(student_id)}}}",
        rf"\newcommand{{\StudentGroupDisplay}}{{{tex_escape(group)}}}",
        rf"\newcommand{{\StudentGroupLine}}{{{group_line}}}",
        rf"\newcommand{{\StudentPdfAuthor}}{{{tex_escape(name)} {tex_escape(student_id)}}}",
        "% FINALIZE_STUDENT_INFO_END",
    ]
)

text = report.read_text(encoding="utf-8")
new_text, count = re.subn(
    r"% FINALIZE_STUDENT_INFO_BEGIN.*?% FINALIZE_STUDENT_INFO_END",
    lambda _: block,
    text,
    count=1,
    flags=re.S,
)
if count != 1:
    raise SystemExit("could not find FINALIZE_STUDENT_INFO block")
report.write_text(new_text, encoding="utf-8")
print(f"updated identity block in {report}")

if report.name == "taxai_optimal_tax_report.tex" and report.parent.name == "report":
    plan = report.parent.parent / "plan.md"
    if plan.exists():
        text = plan.read_text(encoding="utf-8")
        text = text.replace(
            "- 仍需用户提供：真实姓名、学号和小组信息，用于替换报告作者栏并把压缩包命名为真实 `学号+姓名`。",
            f"- 已完成：真实姓名和学号已写入报告；最终压缩包命名为 `{package_name}.zip`。",
        )
        text = text.replace(
            "- 已完成：真实姓名、学号和报告小组字段已写入报告；最终压缩包命名为 `2400013183+陈誉健王恒毅黄乐天.zip`。",
            f"- 已完成：真实姓名和学号已写入报告；最终压缩包命名为 `{package_name}.zip`。",
        )
        plan.write_text(text, encoding="utf-8")
        print(f"updated final status in {plan}")
PY

if [[ "${FINALIZE_SKIP_BUILD:-0}" == "1" ]]; then
  echo "skipping build because FINALIZE_SKIP_BUILD=1"
  exit 0
fi

./scripts/make_figures.sh
./scripts/build_report.sh
./scripts/create_demo_video.sh
PACKAGE_NAME="$PACKAGE_NAME" ./scripts/build_submission_package.sh
STUDENT_NAME="$STUDENT_NAME" \
STUDENT_ID="$STUDENT_ID" \
STUDENT_GROUP="$STUDENT_GROUP" \
PACKAGE_NAME="$PACKAGE_NAME" \
./scripts/run_demo_walkthrough.sh > "$ROOT/demo/demo_walkthrough_transcript.txt" 2>&1
PACKAGE_NAME="$PACKAGE_NAME" ./scripts/build_submission_package.sh
EXPECT_FINAL=1 \
STUDENT_NAME="$STUDENT_NAME" \
STUDENT_ID="$STUDENT_ID" \
STUDENT_GROUP="$STUDENT_GROUP" \
PACKAGE_NAME="$PACKAGE_NAME" \
./scripts/verify_submission.sh

echo "final package: $ROOT/output/$PACKAGE_NAME.zip"
