#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p output

if command -v latexmk >/dev/null 2>&1; then
  TEXINPUTS="$ROOT/report//:" latexmk -g -xelatex -interaction=nonstopmode -halt-on-error \
    -outdir="$ROOT/output/report_build" "$ROOT/report/taxai_optimal_tax_report.tex"
  cp "$ROOT/output/report_build/taxai_optimal_tax_report.pdf" "$ROOT/output/taxai_optimal_tax_report.pdf"
else
  TEXINPUTS="$ROOT/report//:" xelatex -interaction=nonstopmode -halt-on-error -output-directory="$ROOT/output" \
    "$ROOT/report/taxai_optimal_tax_report.tex"
fi
