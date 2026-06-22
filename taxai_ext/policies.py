from __future__ import annotations

from dataclasses import dataclass

import numpy as np


TAU_MAX = 0.2
XI_MAX = 0.05
GOV_SPEND_MAX = 0.3


@dataclass(frozen=True)
class TaxTargets:
    income_tau: float
    income_xi: float
    wealth_tau: float
    wealth_xi: float
    government_spending: float


def _to_raw(value: float, max_value: float) -> float:
    scaled = np.clip(value / max_value, 0.001, 0.99)
    return float(np.clip(2 * scaled - 1, -1, 1))


def tax_targets_to_action(targets: TaxTargets) -> np.ndarray:
    return np.array(
        [
            _to_raw(targets.income_tau, TAU_MAX),
            _to_raw(targets.income_xi, XI_MAX),
            _to_raw(targets.wealth_tau, TAU_MAX),
            _to_raw(targets.wealth_xi, XI_MAX),
            _to_raw(targets.government_spending, GOV_SPEND_MAX),
        ],
        dtype=np.float32,
    )


def fixed_tax_targets(name: str, env=None) -> TaxTargets:
    if name == "free_market":
        return TaxTargets(0.0002, 0.00005, 0.0002, 0.00005, 0.001)
    if name == "low_tax_growth":
        return TaxTargets(0.04, 0.006, 0.01, 0.004, 0.04)
    if name == "balanced_tax":
        return TaxTargets(0.10, 0.018, 0.06, 0.012, 0.12)
    if name == "redistributive_tax":
        return TaxTargets(0.18, 0.035, 0.14, 0.026, 0.22)
    if name == "gini_responsive_tax":
        wealth_gini = float(getattr(env, "wealth_gini", 0.55))
        income_gini = float(getattr(env, "income_gini", 0.50))
        gini_signal = np.clip((max(wealth_gini, income_gini) - 0.35) / 0.45, 0.0, 1.0)
        return TaxTargets(
            income_tau=0.035 + 0.135 * gini_signal,
            income_xi=0.006 + 0.028 * gini_signal,
            wealth_tau=0.015 + 0.145 * gini_signal,
            wealth_xi=0.004 + 0.023 * gini_signal,
            government_spending=0.06 + 0.14 * gini_signal,
        )
    raise KeyError(f"Unknown policy: {name}")


POLICY_NAMES = [
    "free_market",
    "low_tax_growth",
    "balanced_tax",
    "redistributive_tax",
    "gini_responsive_tax",
]


def heuristic_household_action(private_obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = private_obs.shape[0]
    wealth = np.asarray(private_obs[:, 1], dtype=float)
    productivity = np.asarray(private_obs[:, 0], dtype=float)

    wealth_rank = np.argsort(np.argsort(wealth)) / max(1, n - 1)
    prod_rank = np.argsort(np.argsort(productivity)) / max(1, n - 1)

    # TaxAI terminates when aggregate consumption plus government spending
    # exceeds GDP. A high-saving household heuristic is therefore a stronger
    # and fairer hand-coded baseline than a myopic high-consumption rule.
    desired_saving = 0.86 + 0.06 * wealth_rank + 0.02 * prod_rank
    desired_labor = 0.50 - 0.10 * wealth_rank + 0.08 * prod_rank

    desired_saving += rng.normal(0.0, 0.015, size=n)
    desired_labor += rng.normal(0.0, 0.015, size=n)

    desired_saving = np.clip(desired_saving, 0.82, 0.97)
    desired_labor = np.clip(desired_labor, 0.08, 0.85)

    wrapped_saving = np.clip((desired_saving - 0.5) / 0.5, 0.001, 0.99)
    raw_saving = 2 * wrapped_saving - 1
    raw_labor = 2 * desired_labor - 1
    return np.column_stack([raw_saving, raw_labor]).astype(np.float32)


def fixed_policy_action(policy_name: str, env, global_obs, private_obs, rng: np.random.Generator) -> dict:
    gov_action = tax_targets_to_action(fixed_tax_targets(policy_name, env))
    house_action = heuristic_household_action(private_obs, rng)
    return {env.government.name: gov_action, env.households.name: house_action}
