from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from taxai_ext.policies import TaxTargets, tax_targets_to_action


@dataclass(frozen=True)
class MacroRegulatorConfig:
    name: str
    countercyclical: bool = True
    fiscal_sustainability: bool = True
    automatic_stabilizer: bool = True
    resource_shield: bool = True
    tax_smoothing: float = 0.35
    spending_smoothing: float = 0.45


@dataclass
class MacroRegulatorState:
    previous_targets: TaxTargets | None = None
    previous_gdp: float | None = None
    gdp_growth_ema: float = 0.0
    gdp_volatility_ema: float = 0.0
    previous_debt: float | None = None


MACRO_REGULATOR_CONFIGS: dict[str, MacroRegulatorConfig] = {
    "none": MacroRegulatorConfig(
        name="none",
        countercyclical=False,
        fiscal_sustainability=False,
        automatic_stabilizer=False,
        resource_shield=False,
        tax_smoothing=0.0,
        spending_smoothing=0.0,
    ),
    "countercyclical": MacroRegulatorConfig(
        name="countercyclical",
        countercyclical=True,
        fiscal_sustainability=False,
        automatic_stabilizer=False,
        resource_shield=False,
    ),
    "fiscal": MacroRegulatorConfig(
        name="fiscal",
        countercyclical=False,
        fiscal_sustainability=True,
        automatic_stabilizer=False,
        resource_shield=False,
    ),
    "stabilizer": MacroRegulatorConfig(
        name="stabilizer",
        countercyclical=False,
        fiscal_sustainability=False,
        automatic_stabilizer=True,
        resource_shield=False,
    ),
    "shield": MacroRegulatorConfig(
        name="shield",
        countercyclical=False,
        fiscal_sustainability=False,
        automatic_stabilizer=False,
        resource_shield=True,
    ),
    "full": MacroRegulatorConfig(name="full"),
}


def action_to_tax_targets(raw_action: np.ndarray) -> TaxTargets:
    wrapped = np.clip((np.asarray(raw_action, dtype=float) + 1.0) / 2.0, 0.001, 0.99)
    return TaxTargets(
        income_tau=float(wrapped[0] * 0.2),
        income_xi=float(wrapped[1] * 0.05),
        wealth_tau=float(wrapped[2] * 0.2),
        wealth_xi=float(wrapped[3] * 0.05),
        government_spending=float(wrapped[4] * 0.3),
    )


def _smooth(current: float, previous: float | None, weight: float) -> float:
    if previous is None or weight <= 0:
        return current
    return float((1.0 - weight) * current + weight * previous)


def _debt_to_gdp(panel: dict) -> float:
    debt = abs(float(panel.get("government_debt", 0.0)))
    gdp = max(float(panel.get("per_capita_gdp", 0.0)) * max(float(panel.get("n_households", 1.0)), 1.0), 1.0)
    return float(np.clip(debt / gdp, 0.0, 3.0))


def macro_signals(panel: dict, state: MacroRegulatorState, gdp_target: float) -> dict[str, float]:
    gdp = float(panel.get("per_capita_gdp", 0.0))
    growth = 0.0 if state.previous_gdp is None else (gdp - state.previous_gdp) / max(abs(state.previous_gdp), 1.0)
    state.gdp_growth_ema = 0.85 * state.gdp_growth_ema + 0.15 * growth
    state.gdp_volatility_ema = 0.90 * state.gdp_volatility_ema + 0.10 * abs(growth - state.gdp_growth_ema)

    gdp_gap = float(np.clip((gdp_target - gdp) / max(gdp_target, 1.0), -1.0, 1.0))
    recession = float(np.clip(0.65 * max(gdp_gap, 0.0) + 0.35 * max(-state.gdp_growth_ema, 0.0) / 0.06, 0.0, 1.0))
    overheating = float(np.clip(0.60 * max(-gdp_gap, 0.0) + 0.40 * max(state.gdp_growth_ema, 0.0) / 0.10, 0.0, 1.0))
    inequality = float(np.clip((max(panel.get("wealth_gini", 0.0), panel.get("income_gini", 0.0)) - 0.38) / 0.42, 0.0, 1.0))
    bottom_stress = float(np.clip((0.18 - panel.get("bottom50_income_share", 0.18)) / 0.18, 0.0, 1.0))
    resource_ratio = float(panel.get("mean_consumption", 0.0)) / max(float(panel.get("per_capita_gdp", 0.0)), 1.0)
    resource_pressure = float(np.clip((resource_ratio - 0.70) / 0.30, 0.0, 1.0))
    debt_pressure = float(np.clip((_debt_to_gdp(panel) - 0.65) / 0.85, 0.0, 1.0))

    return {
        "gdp_gap": gdp_gap,
        "growth": growth,
        "growth_ema": state.gdp_growth_ema,
        "gdp_volatility": state.gdp_volatility_ema,
        "recession": recession,
        "overheating": overheating,
        "inequality": inequality,
        "bottom_stress": bottom_stress,
        "resource_pressure": resource_pressure,
        "debt_pressure": debt_pressure,
    }


def regulate_government_action(
    raw_action: np.ndarray,
    panel: dict,
    state: MacroRegulatorState,
    config: MacroRegulatorConfig,
    gdp_target: float = 10_000_000.0,
) -> tuple[np.ndarray, dict[str, float]]:
    targets = action_to_tax_targets(raw_action)
    signals = macro_signals(panel, state, gdp_target)

    income_tau = targets.income_tau
    income_xi = targets.income_xi
    wealth_tau = targets.wealth_tau
    wealth_xi = targets.wealth_xi
    spending = targets.government_spending

    if config.countercyclical:
        income_tau += -0.018 * signals["recession"] + 0.012 * signals["overheating"]
        wealth_tau += -0.010 * signals["recession"] + 0.010 * signals["overheating"]
        spending += 0.020 * signals["recession"] - 0.018 * signals["overheating"]

    if config.fiscal_sustainability:
        income_tau += 0.018 * signals["debt_pressure"]
        wealth_tau += 0.022 * signals["debt_pressure"]
        spending -= 0.030 * signals["debt_pressure"]

    if config.automatic_stabilizer:
        stabilizer = max(signals["inequality"], signals["bottom_stress"])
        income_tau += 0.012 * stabilizer
        income_xi += 0.004 * stabilizer
        wealth_tau += 0.026 * stabilizer
        wealth_xi += 0.004 * stabilizer
        spending += 0.018 * signals["bottom_stress"]

    if config.resource_shield:
        income_tau += 0.020 * signals["resource_pressure"]
        wealth_tau += 0.024 * signals["resource_pressure"]
        spending -= 0.055 * signals["resource_pressure"]

    prev = state.previous_targets
    regulated = TaxTargets(
        income_tau=float(np.clip(_smooth(income_tau, None if prev is None else prev.income_tau, config.tax_smoothing), 0.001, 0.19)),
        income_xi=float(np.clip(_smooth(income_xi, None if prev is None else prev.income_xi, config.tax_smoothing), 0.001, 0.045)),
        wealth_tau=float(np.clip(_smooth(wealth_tau, None if prev is None else prev.wealth_tau, config.tax_smoothing), 0.001, 0.19)),
        wealth_xi=float(np.clip(_smooth(wealth_xi, None if prev is None else prev.wealth_xi, config.tax_smoothing), 0.001, 0.045)),
        government_spending=float(np.clip(_smooth(spending, None if prev is None else prev.government_spending, config.spending_smoothing), 0.001, 0.28)),
    )
    state.previous_targets = regulated
    state.previous_gdp = float(panel.get("per_capita_gdp", 0.0))

    diagnostics = {
        **signals,
        "regulated_income_tau": regulated.income_tau,
        "regulated_wealth_tau": regulated.wealth_tau,
        "regulated_government_spending": regulated.government_spending,
        "raw_income_tau": targets.income_tau,
        "raw_wealth_tau": targets.wealth_tau,
        "raw_government_spending": targets.government_spending,
    }
    return tax_targets_to_action(regulated), diagnostics


def regulate_household_action(action: np.ndarray, diagnostics: dict[str, float], enabled: bool) -> np.ndarray:
    if not enabled:
        return action
    adjusted = np.asarray(action, dtype=float).copy()
    pressure = max(float(diagnostics.get("resource_pressure", 0.0)), float(diagnostics.get("debt_pressure", 0.0)) * 0.35)
    recession = float(diagnostics.get("recession", 0.0))

    saving_wrapped = np.clip((adjusted[:, 0] + 1.0) / 2.0, 0.001, 0.99)
    saving = 0.5 + 0.5 * saving_wrapped
    labor = np.clip((adjusted[:, 1] + 1.0) / 2.0, 0.001, 0.99)

    saving = np.clip(saving + 0.040 * pressure - 0.010 * recession, 0.78, 0.995)
    labor = np.clip(labor + 0.030 * recession - 0.020 * pressure, 0.08, 0.99)

    adjusted[:, 0] = 2.0 * ((saving - 0.5) / 0.5) - 1.0
    adjusted[:, 1] = 2.0 * labor - 1.0
    return np.clip(adjusted, -0.99, 0.99).astype(np.float32)
