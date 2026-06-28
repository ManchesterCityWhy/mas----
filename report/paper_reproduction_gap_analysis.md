# TaxAI Paper-Level Reproduction Gap Analysis

This note separates the coursework-level functional reproduction from a full TaxAI paper-level reproduction.
The current project has working MAPPO/MADDPG-style baselines, saved models, evaluation metrics, training curves, and an advanced Stackelberg/CEM extension. It should not be described as a full reproduction of every TaxAI paper experiment.

## Added Commands

```bash
# N=100 MAPPO, default task=social_welfare, quick 20k-step run
./scripts/run_paper_mappo_n100.sh

# N=100 MADDPG, default task=gdp, quick 12k-step run with group metrics
./scripts/run_paper_maddpg_n100.sh
```

To make the runs closer to the paper, increase `MAPPO_STEPS`, `MADDPG_EPOCHS`, and `MADDPG_EPOCH_LENGTH`, and rerun multiple seeds/tasks.

## Gap Matrix

| Requirement | Current status | Supplement | Remaining gap | Time estimate |
| --- | --- | --- | --- | --- |
| Table 2 social-welfare comparison | Small-scale baseline table exists; N=100 quick MAPPO/MADDPG runs are now checked in | scripts/run_paper_mappo_n100.sh and scripts/run_paper_maddpg_n100.sh created N=100 rows | Need longer training and at least 3 seeds for paper-level comparability | quick: Completed locally: MAPPO 20k steps in about 6 min including eval; MADDPG 12k steps in about 1-2 min; paper-level: Two algorithms, 100k-600k steps and 3 seeds: about 8-24+ hours on this machine |
| Figure 3 training curves | Training curves exist for N=10 MAPPO and N=100 MAPPO quick run | N=100 MAPPO script wrote dedicated curve and figure outputs | Need rerun MAPPO/MADDPG on gdp, gini, social_welfare, gdp_gini with common x-axis | quick: The completed one-task N=100 quick pass took under 10 min total; paper-level: Four tasks x two algorithms x multiple seeds: about 1-2 days |
| Figure 5 MADDPG microeconomic analysis | N=100 MADDPG quick run saved group metrics, but the evaluated policy is unstable and terminates early | evaluate_maddpg_model.py now writes --group-output for tax/labor/consumption/utility by wealth group | Need train MADDPG much longer, closer to 6e5 steps, then plot wealthy/middle/poor behavior | quick: Completed short 12k-step run in about 1-2 min; paper-level: 6e5-step run: several hours to >1 day, depending CPU thermal throttling |
| Table 4 scalability | Project has an advanced N=10000 Stackelberg/CEM result, but MARL baselines are not fully scaled | Scripts expose N as an environment variable and N=100 quick runs were completed | MAPPO/MADDPG at N=1000/10000 need substantial optimization or mean-field approximation; coursework scope stops at N=100 | quick: N=100 quick pass completed under 10 min total; paper-level: N=1000/10000 MARL baselines may be impractical on current CPU-only setup |
| Reproducibility package | Submission package already contains core code/results/report/model artifacts | This gap matrix, N=100 summary, and paper-aligned commands document exactly what was reproduced and what remains | Package should be rebuilt after any further long-budget run | quick: 5-10 min; paper-level: Depends on selected training runs |

## Recommended Submission Wording

A careful claim is: this project reproduces the basic MAPPO and MADDPG training/evaluation workflow in TaxAI and adds an advanced large-population Stackelberg/CEM method. The MAPPO/MADDPG experiments are functional reproductions, not complete paper-level replications, because the original paper also reports N=100, multiple tasks, multiple seeds, long training curves, MADDPG micro-behavior analysis, and scalability experiments.

The N=100 quick supplement has now been run: MAPPO completes the 300-year evaluation, while the short MADDPG run saves models and group metrics but remains unstable. A full paper-level reproduction is much larger and should be framed as future work unless all long runs are actually completed.
