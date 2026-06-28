#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p output

if command -v latexmk >/dev/null 2>&1; then
  TEXINPUTS="$ROOT/report//:" latexmk -g -xelatex -interaction=nonstopmode -halt-on-error \
    -outdir="$ROOT/output/report_build" "$ROOT/report/taxai_optimal_tax_report.tex"
  cp "$ROOT/output/report_build/taxai_optimal_tax_report.pdf" "$ROOT/output/taxai_optimal_tax_report.pdf"
elif command -v tectonic >/dev/null 2>&1; then
  mkdir -p "$ROOT/output/report_build"
  set +e
  TEXINPUTS="$ROOT/report//:" tectonic --outdir "$ROOT/output/report_build" "$ROOT/report/taxai_optimal_tax_report.tex"
  status=$?
  set -e
  if [[ $status -ne 0 ]]; then
    cat >&2 <<'MSG'
Tectonic failed before producing the report PDF. On this machine the usual cause
is an uncached Tectonic TeX bundle that cannot be downloaded from the relay.
Install latexmk/xelatex or run Tectonic once with working bundle access, then
rerun scripts/build_report.sh.
MSG
    exit "$status"
  fi
  cp "$ROOT/output/report_build/taxai_optimal_tax_report.pdf" "$ROOT/output/taxai_optimal_tax_report.pdf"
else
  if ! command -v xelatex >/dev/null 2>&1; then
    echo "Missing LaTeX compiler: install latexmk, xelatex, or tectonic to build report/taxai_optimal_tax_report.tex" >&2
    exit 127
  fi
  TEXINPUTS="$ROOT/report//:" xelatex -interaction=nonstopmode -halt-on-error -output-directory="$ROOT/output" \
    "$ROOT/report/taxai_optimal_tax_report.tex"
fi
