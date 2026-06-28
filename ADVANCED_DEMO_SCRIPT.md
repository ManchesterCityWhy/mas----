# Advanced Demo Recording Script

Use this outline to record the demo for the advanced `mas-----main` version.

## 1. Open the task framing

Show `COURSEWORK_STATUS.md` and explain:

- The selected topic is TaxAI optimal tax design.
- The assignment asks for a complete MARL workflow: method, training/evaluation, saved models, result analysis, code, and demo.
- The advanced contribution targets the prompt's hard parts: large-scale households and government-household Stackelberg structure.

## 2. Show the method files

Open:

- `stackelberg/cem300_stackelberg_method.md`
- `stackelberg/deep_rl_stackelberg_method.md`
- `stackelberg/grouped_cem_stackelberg.py`
- `stackelberg/deep_rl_stackelberg.py`

Explain that CEM is the strongest final result and deep RL is a stable extension that still needs GDP improvement.

## 3. Run the advanced walkthrough

Run:

```bash
./scripts/run_advanced_walkthrough.sh
```

Point out:

- `results/advanced_stackelberg_metrics.csv`
- `results/baseline_reproduction_metrics.csv`
- `results/baseline_vs_innovation_metrics.csv`
- `report/figures/baseline_vs_innovation.png`
- `demo/advanced_demo_walkthrough_transcript.txt`
- `report/figures/advanced_stackelberg_summary.png`
- `report/figures/stackelberg_gdp_gini_trajectory.png`
- `report/figures/stackelberg_cem_training_frontier.png`
- `output/advanced_stackelberg_report.pdf`
- `report/taxai_optimal_tax_report.tex`
- `report/icml2022.sty`
- `VERIFY_ADVANCED_ASSETS_PASSED`

## 4. Explain the result

Emphasize:

- CEM grouped Stackelberg: 10,000 households, 300 years, GDP target met, final GDP target met, welfare target met.
- Deep RL Stackelberg: 10,000 households, 100 years, alpha=1.0 deep-only evaluation, welfare/year targets met, GDP target not yet met.
- The report should present CEM as the main successful method and deep RL as an attempted research extension.

## 5. Close with remaining work

Mention:

- The final report should be polished into the required ICML/Word format.
- The generated draft report and figures are evidence for the advanced result.
- The old final-submission verifier still checks the original package layout, while `verify_advanced_assets.py` checks the advanced evidence chain.
- The final named package can be rebuilt with `PACKAGE_NAME="2400013183+陈誉健" ./scripts/finalize_advanced_submission.sh`.
