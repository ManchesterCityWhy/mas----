#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

section() {
  printf '\n========== %s ==========\n' "$1"
}

section "Task"
cat <<'TXT'
Selected coursework topic: TaxAI optimal tax design.
Focus: large-scale households and heterogeneous government-household Stackelberg structure.
TXT

section "Advanced Stackelberg Assets"
find stackelberg -maxdepth 3 -type f \
  \( -name '*.py' -o -name '*.md' -o -name '*.csv' -o -name '*.json' -o -name '*.pt' \) \
  | sort \
  | sed -n '1,120p'

section "Summarize Results"
python3 scripts/summarize_stackelberg_results.py
python3 scripts/summarize_baseline_reproduction.py
python3 - <<'PY'
import csv
from pathlib import Path

path = Path("results/baseline_vs_innovation_metrics.csv")
with path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    print(
        f"{row['category']} | {row['policy']}: N={row['n_households']}, years={row['years']}, "
        f"GDP={float(row['per_capita_gdp']):,.0f}, "
        f"wealth_gini={float(row['wealth_gini']):.3f}, "
        f"gdp_target_met={row['gdp_target_met']}, welfare_target_met={row['welfare_target_met']}"
    )
PY

section "Build Figures And Draft Report"
python3 scripts/make_baseline_figures.py
python3 scripts/make_stackelberg_figures.py
python3 scripts/build_advanced_report.py
python3 scripts/build_advanced_package.py
ls -lh \
  results/baseline_reproduction_metrics.csv \
  results/baseline_vs_innovation_metrics.csv \
  results/advanced_stackelberg_metrics.csv \
  report/figures/baseline_vs_innovation.png \
  report/figures/advanced_stackelberg_summary.png \
  report/figures/stackelberg_gdp_gini_trajectory.png \
  report/figures/stackelberg_cem_training_frontier.png \
  report/figures/stackelberg_group_outcomes.png \
  output/advanced_stackelberg_report.pdf \
  output/advanced_stackelberg_submission.zip

section "Verify Advanced Evidence Chain"
python3 scripts/verify_baseline_reproduction.py
python3 scripts/verify_advanced_assets.py

section "Remaining Final Submission Work"
cat <<'TXT'
Current package status:
1. Baseline reproduction evidence, advanced results, figures, report source, report PDF, transcript, and model files are packaged.
2. The final named zip can be rebuilt with PACKAGE_NAME="2400013183+陈誉健" ./scripts/finalize_advanced_submission.sh.
3. The only manual submission asset still worth adding is a real screen-recorded MP4 demo based on this walkthrough.
TXT
