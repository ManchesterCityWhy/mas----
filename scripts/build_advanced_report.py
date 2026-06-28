from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "advanced_stackelberg_report.pdf"
SOURCE = ROOT / "report" / "advanced_stackelberg_report_source.md"
FIGURES = ROOT / "report" / "figures"
ADVANCED_SUMMARY = ROOT / "results" / "advanced_stackelberg_metrics.csv"
BASELINE_SUMMARY = ROOT / "results" / "baseline_reproduction_metrics.csv"

PAGE_W, PAGE_H = fitz.paper_size("a4")
MARGIN = 48
BOTTOM = 790


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metric(row: dict[str, str], key: str) -> str:
    value = row.get(key, "")
    try:
        number = float(value)
    except Exception:
        return value
    if abs(number) >= 10000:
        return f"{number:,.0f}"
    return f"{number:.4g}"


def wrap(text: str, width: int = 92) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def make_source(cem: dict[str, str], deep: dict[str, str], best_baseline: dict[str, str]) -> str:
    return f"""# TaxAI Optimal Tax Design: Grouped Mean-Field Stackelberg Policy Search

## Abstract

This report studies the TaxAI optimal tax design task from the course multi-agent reinforcement learning assignment. The project first preserves a baseline reproduction line, including fixed tax heuristics, MADDPG-style policies, enhanced-observation MADDPG, and HARL-HATRPO/MAPPO wrappers. It then develops an advanced large-population method that models the government-household interaction as a Stackelberg game. The final method combines grouped mean-field household representation with Cross-Entropy Method (CEM) policy search over interpretable economic parameters.

The best checked-in result is the CEM grouped Stackelberg policy with 10,000 households and a 300-year horizon. It completes the full rollout with per-capita GDP {metric(cem, 'per_capita_gdp')}, final per-capita GDP {metric(cem, 'final_per_capita_gdp')}, wealth Gini {metric(cem, 'wealth_gini')}, income Gini {metric(cem, 'income_gini')}, GDP target met = {cem['gdp_target_met']}, and welfare target met = {cem['welfare_target_met']}. A CEM-initialized deep RL extension is also implemented and evaluated with alpha = 1.0, meaning deep-policy-only final actions, but it has not yet matched the GDP performance of CEM.

## 1. Assignment And Problem Setting

The selected assignment topic is TaxAI optimal tax design. The coursework asks for a complete multi-agent reinforcement learning workflow: algorithm design or baseline reproduction, training and evaluation, saved models, result analysis, source code, and a demo recording. The innovation prompt explicitly highlights two difficult directions: large-scale household handling and heterogeneous government-household decision making. In TaxAI, these two directions naturally meet because one government policy affects many heterogeneous households over a long economic horizon.

The government observes aggregate economic statistics and chooses tax and spending actions. Households observe private economic states and choose saving and labor actions. The government and households therefore have different observation spaces, action spaces, and optimization incentives. This motivates a Stackelberg formulation: the government is treated as a leader that sets tax and public spending policy, while households are followers that react through labor and saving behavior.

## 2. Baseline Reproduction

Stage 1 keeps the baseline reproduction evidence separate from the innovation result. The baseline table includes fixed heuristic tax policies, an enhanced responsive tax heuristic, MADDPG, enhanced-observation MADDPG, HARL-HATRPO, and a new HARL-MAPPO reproduction. These results are summarized in `results/baseline_reproduction_metrics.csv`.

The strongest archived baseline-style result is:

- method: {best_baseline['method']}
- policy: {best_baseline['policy']}
- households: {best_baseline['n_households']}
- years: {best_baseline['years']}
- per-capita GDP: {metric(best_baseline, 'per_capita_gdp')}
- average social welfare: {metric(best_baseline, 'average_social_welfare')}
- wealth Gini: {metric(best_baseline, 'wealth_gini')}
- income Gini: {metric(best_baseline, 'income_gini')}

This baseline completes the 300-year small-scale TaxAI setting and is useful as evidence that the reproduction workflow is present. The comparison with the CEM result should be framed carefully: the baselines are reproduced on the 10-household setting, while the innovation result targets a much larger 10,000-household Stackelberg extension.

## 3. Grouped Mean-Field Stackelberg Method

The main innovation is a grouped mean-field Stackelberg method. Instead of creating one independent actor for every household, the method groups households by economically meaningful distributional features:

```
wealth decile x productivity quintile x liquidity indicator
```

This gives at most 10 x 5 x 2 = 100 groups. The grouping keeps important household heterogeneity while avoiding the cost and instability of directly representing 10,000 independent agents.

The government policy is parameterized as a function of aggregate economic statistics, inequality, GDP gap, time phase, and resource pressure. It outputs five action dimensions: income tax level, income tax shape, wealth tax level, wealth tax shape, and government spending. The household response policy is parameterized as a function of productivity, wealth, ranks, liquidity, and group identity, and outputs saving and labor behavior.

## 4. CEM Policy Search

The CEM search operates in a 41-dimensional interpretable policy-parameter space. Each candidate parameter vector defines a complete government-household response rule. Candidate policies are sampled from a bounded Gaussian distribution, rolled out in TaxAI, scored by long-horizon economic performance, and filtered through elite selection. The elite candidates then update the next sampling distribution.

The scoring function rewards completion, per-capita GDP, final per-capita GDP, and welfare, while penalizing early termination, GDP target gaps, welfare gaps, and inequality. The implementation also uses seed policies, bounded parameters, antithetic sampling, smoothed mean/std updates, and a minimum standard deviation floor. This makes the method more stable than pure random search and more interpretable than a fully black-box neural policy.

## 5. Deep RL Extension

The deep RL line uses the successful CEM policy as a teacher. It contains behavior cloning warm start, grouped mean-field features, government and household actor-critic networks, PPO-style clipped updates, and Stackelberg-style alternating training. Final evaluation uses alpha = 1.0, so the executed actions come from the deep policy rather than a CEM mixture.

The current deep RL result is stable but weaker than CEM:

- households: {deep['n_households']}
- years: {deep['years']}
- per-capita GDP: {metric(deep, 'per_capita_gdp')}
- final per-capita GDP: {metric(deep, 'final_per_capita_gdp')}
- wealth Gini: {metric(deep, 'wealth_gini')}
- income Gini: {metric(deep, 'income_gini')}
- GDP target met: {deep['gdp_target_met']}
- welfare target met: {deep['welfare_target_met']}

This suggests that CEM teacher initialization helps stabilize large-N deep policies, but long-horizon GDP optimization remains difficult for deep RL.

## 6. Main Result

The strongest result is the CEM grouped Stackelberg policy:

- households: {cem['n_households']}
- years: {cem['years']}
- per-capita GDP: {metric(cem, 'per_capita_gdp')}
- final per-capita GDP: {metric(cem, 'final_per_capita_gdp')}
- mean household utility: {metric(cem, 'mean_household_utility')}
- wealth Gini: {metric(cem, 'wealth_gini')}
- income Gini: {metric(cem, 'income_gini')}
- completed: {cem['completed']}
- GDP target met: {cem['gdp_target_met']}
- final GDP target met: {cem['final_gdp_target_met']}
- welfare target met: {cem['welfare_target_met']}

The result completes 300 years with 10,000 households and reaches the GDP, final GDP, and welfare targets. It is therefore the main result to emphasize in the final presentation and demo.

## 7. Analysis

The CEM method works well because it searches a structured economic policy space instead of learning an unconstrained black-box policy from scratch. Its parameters encode government responses to inequality, GDP gap, time phase, and resource pressure, and household responses to wealth, productivity, liquidity, and group membership. This reduces the exploration burden and gives the search stable long-horizon behavior.

The baseline results are useful but smaller in scale. MAPPO and HATRPO both complete the 300-year 10-household setting under the stable TaxAI-HARL wrapper, while the CEM method is the best large-N result. The deep RL extension is important as an exploratory bridge between CEM and neural MARL, but it currently underperforms CEM on GDP.

## 8. Limitations And Future Work

The main limitation is that the strongest result is a CEM policy-search result rather than a pure deep RL result. The comparison between small-scale baselines and large-N CEM is also not a perfectly controlled same-scale ablation. In addition to the ablation plan, the project now includes evaluation-only component ablations for the final CEM policy. These show that removing government adaptive feedback causes early termination, removing late-phase feedback sharply reduces final GDP, and replacing the final CEM policy with a seed policy loses substantial GDP. Resource feedback and household heterogeneity show GDP-inequality trade-offs, which is reported as a limitation rather than hidden.

## References

- TaxAI: Foundation Model for Economic Policy Design.
- Schulman et al., Proximal Policy Optimization Algorithms.
- Mnih et al., Human-level control through deep reinforcement learning.
- Haarnoja et al., Soft Actor-Critic Algorithms and Applications.
- Cross-Entropy Method literature for stochastic policy search and rare-event optimization.
"""


def add_text(page: fitz.Page, x: float, y: float, text: str, size: int = 10) -> float:
    width = 80 if size <= 10 else 62
    for para in text.split("\n"):
        if y > BOTTOM:
            return y
        if not para.strip():
            y += size + 5
            continue
        for line in textwrap.wrap(para, width=width):
            if y > BOTTOM:
                return y
            page.insert_text((x, y), line, fontsize=size, fontname="helv", color=(0.08, 0.08, 0.08))
            y += size + 4
    return y


def add_page(doc: fitz.Document, title: str) -> tuple[fitz.Page, float]:
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    y = MARGIN
    y = add_text(page, MARGIN, y, title, size=18) + 8
    return page, y


def add_image(page: fitz.Page, path: Path, y: float, height: float = 250) -> float:
    rect = fitz.Rect(MARGIN, y, PAGE_W - MARGIN, y + height)
    page.insert_image(rect, filename=str(path), keep_proportion=True)
    return y + height + 18


def add_wrapped_section(doc: fitz.Document, title: str, paragraphs: list[str]) -> None:
    page, y = add_page(doc, title)
    for para in paragraphs:
        new_y = add_text(page, MARGIN, y, para, size=10)
        if new_y > BOTTOM:
            page, y = add_page(doc, title + " (continued)")
            new_y = add_text(page, MARGIN, y, para, size=10)
        y = new_y + 6


def build() -> None:
    advanced = read_rows(ADVANCED_SUMMARY)
    baselines = read_rows(BASELINE_SUMMARY)
    cem = next(row for row in advanced if row["policy"] == "cem_grouped_stackelberg")
    deep = next(row for row in advanced if row["policy"] == "deep_rl_alpha_1")
    best_baseline = max(baselines, key=lambda row: float(row["per_capita_gdp"]))

    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    SOURCE.write_text(make_source(cem, deep, best_baseline), encoding="utf-8")

    doc = fitz.open()

    add_wrapped_section(
        doc,
        "TaxAI Optimal Tax Design: Grouped Mean-Field Stackelberg Policy Search",
        [
            "Abstract. This report studies the TaxAI optimal tax design task. The project first preserves a baseline reproduction line, including fixed tax heuristics, MADDPG-style policies, enhanced-observation MADDPG, and HARL-HATRPO/MAPPO wrappers. It then develops an advanced large-population method that models the government-household interaction as a Stackelberg game.",
            f"The best checked-in result is the CEM grouped Stackelberg policy with {cem['n_households']} households and a {cem['years']}-year horizon. It completes the rollout with per-capita GDP {metric(cem, 'per_capita_gdp')}, final per-capita GDP {metric(cem, 'final_per_capita_gdp')}, wealth Gini {metric(cem, 'wealth_gini')}, income Gini {metric(cem, 'income_gini')}, GDP target met = {cem['gdp_target_met']}, and welfare target met = {cem['welfare_target_met']}.",
            "The selected assignment topic is TaxAI optimal tax design. The coursework asks for a complete multi-agent reinforcement learning workflow: algorithm design or baseline reproduction, training and evaluation, saved models, result analysis, source code, and a demo recording. The innovation prompt explicitly highlights large-scale household handling and heterogeneous government-household decision making.",
        ],
    )

    page, y = add_page(doc, "Baseline Reproduction")
    y = add_text(page, MARGIN, y, "Stage 1 keeps baseline reproduction evidence separate from the innovation result. The baseline table includes fixed tax policies, an enhanced responsive heuristic, MADDPG, enhanced-observation MADDPG, HARL-HATRPO, and HARL-MAPPO.", size=10) + 6
    y = add_image(page, FIGURES / "baseline_vs_innovation.png", y, height=330)
    add_text(
        page,
        MARGIN,
        y,
        f"The strongest archived baseline is {best_baseline['method']} with {best_baseline['n_households']} households, {best_baseline['years']} years, per-capita GDP {metric(best_baseline, 'per_capita_gdp')}, wealth Gini {metric(best_baseline, 'wealth_gini')}, and income Gini {metric(best_baseline, 'income_gini')}. This demonstrates the reproduction workflow before moving to the large-N innovation.",
        size=10,
    )

    page, y = add_page(doc, "Training Curves And Final Effects")
    y = add_image(page, FIGURES / "training_curve_comparison.png", y, height=250)
    y = add_text(page, MARGIN, y, "The comparison combines the MAPPO reproduction curve, the CEM elite-search curve, and the deep-RL evaluation GDP curve. The scales differ, but together they show the reproduced MARL baseline, policy-search innovation, and deep-RL extension.", size=10) + 6
    add_image(page, FIGURES / "final_policy_effects.png", y, height=300)

    add_wrapped_section(
        doc,
        "Grouped Mean-Field Stackelberg Method",
        [
            "The main innovation is a grouped mean-field Stackelberg method. In TaxAI, the government and households are heterogeneous agents with different observations, actions, and objectives. The government acts as a leader that sets tax and public spending policy; households are followers that react through saving and labor choices.",
            "To scale to 10,000 households, the method groups households by wealth decile, productivity quintile, and liquidity indicator. This gives at most 100 groups. The representation preserves important distributional heterogeneity while avoiding one independent actor per household.",
            "The government policy uses aggregate economic statistics, inequality signals, GDP gap, time phase, and resource pressure to output income tax level, income tax shape, wealth tax level, wealth tax shape, and government spending. The household policy uses productivity, wealth, ranks, liquidity, and group identity to output saving and labor behavior.",
        ],
    )

    add_wrapped_section(
        doc,
        "CEM Policy Search",
        [
            "The CEM search operates in a 41-dimensional interpretable policy-parameter space. Each candidate parameter vector defines a complete government-household response rule. Candidate policies are sampled from a bounded Gaussian distribution, rolled out in TaxAI, scored by economic performance, and filtered through elite selection.",
            "The scoring function rewards completion, per-capita GDP, final per-capita GDP, and welfare, while penalizing early termination, GDP target gaps, welfare gaps, and inequality. The implementation also uses seed policies, bounded parameters, antithetic sampling, smoothed mean/std updates, and a minimum standard deviation floor.",
            f"The final CEM result completes {cem['years']} years with {cem['n_households']} households. It reaches per-capita GDP {metric(cem, 'per_capita_gdp')} and final per-capita GDP {metric(cem, 'final_per_capita_gdp')}, while reporting wealth Gini {metric(cem, 'wealth_gini')} and income Gini {metric(cem, 'income_gini')}.",
        ],
    )

    page, y = add_page(doc, "Main Results")
    y = add_image(page, FIGURES / "advanced_stackelberg_summary.png", y, height=220)
    y = add_text(page, MARGIN, y, "The CEM grouped Stackelberg policy is the strongest result. Deep RL is stable and deep-only at final evaluation, but it has not yet matched the GDP target reached by CEM.", size=10) + 6
    add_image(page, FIGURES / "stackelberg_gdp_gini_trajectory.png", y, height=270)

    page, y = add_page(doc, "Training And Household Evidence")
    y = add_image(page, FIGURES / "stackelberg_cem_training_frontier.png", y, height=260)
    y = add_text(page, MARGIN, y, "The CEM candidate frontier shows that elite search finds policies that complete the long horizon while reaching high GDP. The group-outcome figure shows heterogeneous wealth, income, labor, and tax outcomes across sampled household groups.", size=10) + 6
    add_image(page, FIGURES / "stackelberg_group_outcomes.png", y, height=230)

    add_wrapped_section(
        doc,
        "Deep RL Extension And Discussion",
        [
            "The deep RL line uses the CEM policy as a teacher. It includes behavior cloning warm start, grouped mean-field features, government and household actor-critic networks, PPO-style clipped updates, and Stackelberg-style alternating training.",
            f"Final evaluation uses alpha = {deep['alpha']}, so executed actions come from the deep policy rather than a CEM mixture. The run completes {deep['years']} years with per-capita GDP {metric(deep, 'per_capita_gdp')}, welfare target met = {deep['welfare_target_met']}, and GDP target met = {deep['gdp_target_met']}.",
            "This suggests that CEM teacher initialization helps stabilize large-N deep policies, but long-horizon GDP optimization remains difficult for deep RL. The CEM result should therefore be presented as the final main method, while deep RL is a meaningful extension and future-work direction.",
        ],
    )

    add_wrapped_section(
        doc,
        "Ablation Study",
        [
            "A concrete ablation matrix is included in results/ablation_experiment_plan.csv and report/ablation_experiment_design.md. We also ran evaluation-only component ablations for the final CEM policy; results are in results/stackelberg_ablation_summary.csv and report/stackelberg_ablation_results.md.",
            "The strongest findings are: removing government adaptive feedback terminates at about 137 years on average; removing late-phase feedback completes the horizon but lowers final GDP by more than 1.1e7; replacing the final CEM policy with the seed policy lowers average GDP by more than 8e6.",
            "Resource feedback and household heterogeneity are more nuanced: removing them can slightly raise GDP in this fixed-policy evaluation, but at the cost of worse inequality or weaker interpretability. This supports a balanced claim: the main method's advantage comes from structured CEM search, macro feedback, and long-horizon adaptation, while some group/constraint terms are trade-off controls rather than monotonic GDP boosters.",
        ],
    )

    add_wrapped_section(
        doc,
        "Limitations, Future Work, And References",
        [
            "The main limitation is that the strongest result is a CEM policy-search result rather than a pure deep RL result. The component ablations are evaluation-only, so they isolate design terms in the final policy but do not fully retrain each variant.",
            "Future work should rerun selected baselines under the same large-N approximation, improve deep RL reward shaping, train with longer final horizons, and add ablations for productivity normalization, warm starts, and grouping choices.",
            "References: TaxAI: Foundation Model for Economic Policy Design; Schulman et al., Proximal Policy Optimization Algorithms; Mnih et al., Human-level control through deep reinforcement learning; Haarnoja et al., Soft Actor-Critic Algorithms and Applications; Cross-Entropy Method literature for stochastic policy search and rare-event optimization.",
        ],
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"wrote {SOURCE}")
    print(f"wrote {OUTPUT} ({len(doc)} pages)")
    doc.close()


if __name__ == "__main__":
    build()
