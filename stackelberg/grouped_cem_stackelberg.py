from __future__ import annotations

import argparse
import faulthandler
import json
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from taxai_ext.common import ROOT, add_taxai_to_path, load_config, set_global_seed, taxai_cwd
from taxai_ext.policies import TaxTargets, tax_targets_to_action


add_taxai_to_path()


STACKELBERG_DIR = ROOT / "stackelberg"
STACKELBERG_RESULTS_DIR = STACKELBERG_DIR / "results" / "cem"
STACKELBERG_MODEL_DIR = STACKELBERG_DIR / "models" / "grouped_stackelberg_cem300_10000"
HIGH_GROWTH_POLICY = STACKELBERG_DIR / "models" / "grouped_stackelberg_highgrowth_10000" / "best_policy.json"
STABLE_POLICY = STACKELBERG_DIR / "models" / "grouped_stackelberg_10000" / "best_policy.json"
POLICY_GDP_TARGET = 10_000_000.0
LATE_PHASE_START = 0.14
LATE_PHASE_WIDTH = 0.12


@dataclass
class PolicyParams:
    income_tau_base: float = 0.025
    income_tau_gini: float = 0.035
    income_xi_base: float = 0.004
    income_xi_gini: float = 0.006
    wealth_tau_base: float = 0.006
    wealth_tau_gini: float = 0.030
    wealth_xi_base: float = 0.003
    wealth_xi_gini: float = 0.006
    spending_base: float = 0.018
    spending_gini: float = 0.030
    saving_base: float = 0.900
    saving_wealth: float = 0.045
    saving_productivity: float = 0.015
    saving_liquidity: float = -0.020
    labor_base: float = 0.720
    labor_wealth: float = -0.050
    labor_productivity: float = 0.090
    labor_liquidity: float = 0.040
    noise: float = 0.006
    income_tau_time: float = 0.000
    income_xi_time: float = 0.000
    wealth_tau_time: float = 0.000
    wealth_xi_time: float = 0.000
    spending_time: float = 0.000
    spending_gdp_gap: float = 0.000
    saving_time: float = 0.000
    saving_gdp_gap: float = 0.000
    labor_time: float = 0.000
    labor_gdp_gap: float = 0.000
    income_tau_late: float = 0.000
    income_xi_late: float = 0.000
    wealth_tau_late: float = 0.000
    wealth_xi_late: float = 0.000
    spending_late: float = 0.000
    saving_late: float = 0.000
    labor_late: float = 0.000
    income_tau_resource: float = 0.000
    wealth_tau_resource: float = 0.000
    spending_resource: float = 0.000
    saving_resource: float = 0.000
    labor_resource: float = 0.000


PARAM_BOUNDS = {
    "income_tau_base": (0.002, 0.070),
    "income_tau_gini": (0.000, 0.090),
    "income_xi_base": (0.001, 0.012),
    "income_xi_gini": (0.000, 0.018),
    "wealth_tau_base": (0.001, 0.050),
    "wealth_tau_gini": (0.000, 0.090),
    "wealth_xi_base": (0.001, 0.010),
    "wealth_xi_gini": (0.000, 0.018),
    "spending_base": (0.001, 0.080),
    "spending_gini": (0.000, 0.090),
    "saving_base": (0.840, 0.995),
    "saving_wealth": (0.000, 0.110),
    "saving_productivity": (-0.020, 0.080),
    "saving_liquidity": (-0.060, 0.020),
    "labor_base": (0.560, 1.020),
    "labor_wealth": (-0.160, 0.060),
    "labor_productivity": (0.000, 0.260),
    "labor_liquidity": (0.000, 0.160),
    "noise": (0.000, 0.015),
    "income_tau_time": (-0.050, 0.050),
    "income_xi_time": (-0.008, 0.008),
    "wealth_tau_time": (-0.040, 0.040),
    "wealth_xi_time": (-0.008, 0.008),
    "spending_time": (-0.060, 0.060),
    "spending_gdp_gap": (-0.060, 0.030),
    "saving_time": (-0.080, 0.040),
    "saving_gdp_gap": (-0.020, 0.080),
    "labor_time": (-0.280, 0.080),
    "labor_gdp_gap": (0.000, 0.250),
    "income_tau_late": (-0.050, 0.080),
    "income_xi_late": (-0.010, 0.010),
    "wealth_tau_late": (-0.040, 0.070),
    "wealth_xi_late": (-0.010, 0.010),
    "spending_late": (-0.060, 0.060),
    "saving_late": (-0.140, 0.060),
    "labor_late": (-0.300, 0.140),
    "income_tau_resource": (0.000, 0.120),
    "wealth_tau_resource": (0.000, 0.120),
    "spending_resource": (-0.080, 0.020),
    "saving_resource": (0.000, 0.120),
    "labor_resource": (-0.120, 0.080),
}


def install_fast_large_n_updates(normalize_productivity: bool = False, productivity_target: float | None = None):
    if "quantecon" not in sys.modules:
        quantecon_stub = types.ModuleType("quantecon")
        quantecon_stub.lorenz_curve = lambda wealths: (
            np.linspace(0.0, 1.0, len(wealths) + 1),
            np.linspace(0.0, 1.0, len(wealths) + 1),
        )
        sys.modules["quantecon"] = quantecon_stub
    from entities.household import Household

    def generate_e_ability_fast(self):
        e_past = np.asarray(self.e_array, dtype=float).copy()
        normal = e_past[:, 0]
        normal_nonzero = normal[normal > 0]
        e_past_mean = float(np.mean(normal_nonzero)) if len(normal_nonzero) else float(np.mean(np.maximum(normal, 1e-8)))
        superstar_past = e_past[:, 1] > 0
        draws = np.random.rand(self.n_households)
        next_e_array = np.zeros_like(e_past)

        normal_mask = ~superstar_past
        normal_to_super = normal_mask & (draws < self.e_p)
        normal_stay = normal_mask & ~normal_to_super
        next_e_array[normal_to_super, 1] = self.super_e * e_past_mean
        if np.any(normal_stay):
            shocks = self.sigma_e * np.random.randn(np.sum(normal_stay))
            next_e_array[normal_stay, 0] = np.exp(self.rho_e * np.log(np.maximum(e_past[normal_stay, 0], 1e-8)) + shocks)

        super_mask = superstar_past
        super_stay = super_mask & (draws < self.e_q)
        super_to_normal = super_mask & ~super_stay
        next_e_array[super_stay, 1] = self.super_e * e_past_mean
        if np.any(super_to_normal):
            low = float(np.min(normal_nonzero)) if len(normal_nonzero) else 1e-8
            high = float(np.max(normal_nonzero)) if len(normal_nonzero) else max(low, e_past_mean)
            next_e_array[super_to_normal, 0] = np.random.uniform(low, high, size=np.sum(super_to_normal))

        if normalize_productivity:
            target_mean = productivity_target
            if target_mean is None or target_mean <= 0:
                target_base = getattr(self, "e_0", None)
                target_mean = float(np.mean(target_base)) if target_base is not None else e_past_mean
            current_mean = float(np.mean(np.sum(next_e_array, axis=1)))
            if current_mean > 1e-8:
                next_e_array *= float(target_mean) / current_mean

        self.e_past = e_past
        self.e_array = next_e_array
        self.e = np.sum(next_e_array, axis=1, keepdims=True)

    Household.generate_e_ability = generate_e_ability_fast


    return Household


def make_fast_env_class():
    from env.env_core import economic_society

    class FastLargeEconomicSociety(economic_society):
        def get_obs(self):
            income = np.asarray(self.income, dtype=float).reshape(-1)
            wealth = np.asarray(self.households.at_next, dtype=float).reshape(-1)
            e = np.asarray(self.households.e, dtype=float).reshape(-1)
            n = self.households.n_households
            top_n = max(1, int(0.1 * n))
            bottom_start = min(n, int(0.5 * n))

            income_order = np.argsort(income)[::-1]
            wealth_order = np.argsort(wealth)[::-1]
            top10_income_index = income_order[:top_n]
            bottom50_income_index = income_order[bottom_start:]
            top10_wealth_index = wealth_order[:top_n]
            bottom50_wealth_index = wealth_order[bottom_start:]

            global_obs = np.array(
                [
                    float(np.mean(wealth[top10_wealth_index])),
                    float(np.mean(income[top10_income_index])),
                    float(np.mean(e[top10_income_index])),
                    float(np.mean(wealth[bottom50_wealth_index])),
                    float(np.mean(income[bottom50_income_index])),
                    float(np.mean(e[bottom50_income_index])),
                    float(self.WageRate),
                ],
                dtype=np.float32,
            )
            private_obs = np.column_stack([e, wealth]).astype(np.float32)
            return global_obs, private_obs

        def gini_coef(self, wealths):
            values = np.asarray(wealths, dtype=float).reshape(-1)
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            min_value = values.min(initial=0.0)
            if min_value < 0:
                values = values - min_value
            total = float(values.sum())
            if total <= 0:
                return 0.0
            sorted_values = np.sort(values)
            n = len(sorted_values)
            weighted_sum = np.sum((np.arange(1, n + 1) * sorted_values))
            return float((2.0 * weighted_sum) / (n * total) - (n + 1.0) / n)

    return FastLargeEconomicSociety


def _clip_param(name: str, value: float) -> float:
    lo, hi = PARAM_BOUNDS[name]
    return float(np.clip(value, lo, hi))


def _params_to_vector(params: PolicyParams) -> np.ndarray:
    return np.array([getattr(params, name) for name in PARAM_BOUNDS], dtype=float)


def _vector_to_params(vector: np.ndarray) -> PolicyParams:
    values = {name: _clip_param(name, float(vector[i])) for i, name in enumerate(PARAM_BOUNDS)}
    return PolicyParams(**values)


def load_policy_params(path: Path | None) -> PolicyParams | None:
    if path is None or not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    params = payload.get("params", payload)
    return PolicyParams(**params)


def make_env(
    config: str,
    n_households: int,
    task: str,
    seed: int,
    episode_length: int,
    normalize_productivity: bool = False,
    productivity_target: float | None = None,
):
    debug(f"make_env start n={n_households} seed={seed}")
    cfg = load_config(config=config, n_households=n_households, task=task, seed=seed)
    if n_households >= 1000:
        install_fast_large_n_updates(normalize_productivity=normalize_productivity, productivity_target=productivity_target)
        env_cls = make_fast_env_class()
    else:
        from env.env_core import economic_society

        env_cls = economic_society
    with taxai_cwd():
        env = env_cls(cfg.Environment)
    env.episode_length = int(episode_length)
    debug(f"make_env done n={n_households} seed={seed}")
    return env


def debug(message: str) -> None:
    if "--verbose" in sys.argv:
        print(f"[stackelberg] {message}", flush=True)


def safe_gini(env, values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float).reshape(-1)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    min_value = values.min(initial=0.0)
    if min_value < 0:
        values = values - min_value
    if values.sum() <= 0:
        return 0.0
    return float(env.gini_coef(values))


def share(values: np.ndarray, cutoff: float, top: bool) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    min_value = arr.min(initial=0.0)
    if min_value < 0:
        arr = arr - min_value
    total = float(arr.sum())
    if total <= 0:
        return 0.0
    order = np.argsort(arr)
    n = len(arr)
    if top:
        idx = order[int((1.0 - cutoff) * n) :]
    else:
        idx = order[: max(1, int(cutoff * n))]
    return float(arr[idx].sum() / total)


def economic_panel(env, previous_gdp: float | None = None) -> dict:
    wealth = np.asarray(env.households.at_next, dtype=float).reshape(-1)
    income = np.asarray(getattr(env, "post_income", getattr(env, "income", wealth)), dtype=float).reshape(-1)
    productivity = np.asarray(env.households.e, dtype=float).reshape(-1)
    labor = np.asarray(getattr(env, "ht", np.zeros_like(wealth)), dtype=float).reshape(-1)
    saving = np.asarray(getattr(env, "saving_p", np.zeros_like(wealth)), dtype=float).reshape(-1)
    consumption = np.asarray(getattr(env, "consumption", np.zeros_like(wealth)), dtype=float).reshape(-1)
    tax = np.asarray(getattr(env, "tax_array", np.zeros_like(wealth)), dtype=float).reshape(-1)
    per_capita_gdp = float(getattr(env, "per_household_gdp", 0.0))
    total_gdp = per_capita_gdp * max(1, int(getattr(env.households, "n_households", len(wealth))))
    government_debt = float(getattr(env, "Bt", 0.0))
    next_government_debt = float(getattr(env, "Bt_next", government_debt))
    quantiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    out = {
        "n_households": int(getattr(env.households, "n_households", len(wealth))),
        "per_capita_gdp": per_capita_gdp,
        "gdp_growth": 0.0 if not previous_gdp else float((per_capita_gdp - previous_gdp) / max(abs(previous_gdp), 1.0)),
        "wage_rate": float(getattr(env, "WageRate", 0.0)),
        "interest_rate": float(getattr(env, "interest_rate", 0.0)),
        "aggregate_capital": float(getattr(env, "Kt", 0.0)),
        "aggregate_labor": float(getattr(env, "Lt", 0.0)),
        "government_debt": government_debt,
        "next_government_debt": next_government_debt,
        "debt_to_gdp": float(abs(government_debt) / max(total_gdp, 1.0)),
        "deficit_to_gdp": float((next_government_debt - government_debt) / max(total_gdp, 1.0)),
        "wealth_gini": safe_gini(env, wealth),
        "income_gini": safe_gini(env, income),
        "mean_wealth": float(np.mean(wealth)),
        "mean_income": float(np.mean(income)),
        "mean_productivity": float(np.mean(productivity)),
        "mean_labor": float(np.mean(labor)),
        "mean_saving": float(np.mean(saving)),
        "mean_consumption": float(np.mean(consumption)),
        "mean_tax": float(np.mean(tax)),
        "top1_wealth_share": share(wealth, 0.01, True),
        "top10_wealth_share": share(wealth, 0.10, True),
        "bottom50_wealth_share": share(wealth, 0.50, False),
        "top10_income_share": share(income, 0.10, True),
        "bottom50_income_share": share(income, 0.50, False),
    }
    for q in quantiles:
        out[f"wealth_p{q}"] = float(np.percentile(wealth, q))
        out[f"income_p{q}"] = float(np.percentile(income, q))
        out[f"productivity_p{q}"] = float(np.percentile(productivity, q))
    return out


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks / max(1, len(values) - 1)


def group_ids(wealth_rank: np.ndarray, prod_rank: np.ndarray, liquidity: np.ndarray) -> np.ndarray:
    wealth_decile = np.minimum((wealth_rank * 10).astype(int), 9)
    prod_quintile = np.minimum((prod_rank * 5).astype(int), 4)
    return ((wealth_decile * 5 + prod_quintile) * 2 + liquidity.astype(int)).astype(int)


def government_action(params: PolicyParams, panel: dict) -> np.ndarray:
    gini_signal = np.clip((max(panel["wealth_gini"], panel["income_gini"]) - 0.35) / 0.45, 0.0, 1.0)
    time_signal = float(np.clip(panel.get("time_fraction", 0.0), 0.0, 1.0))
    late_signal = float(np.clip((time_signal - LATE_PHASE_START) / LATE_PHASE_WIDTH, 0.0, 1.0))
    gdp_gap_signal = float(np.clip((POLICY_GDP_TARGET - panel.get("per_capita_gdp", 0.0)) / POLICY_GDP_TARGET, 0.0, 1.0))
    resource_ratio = panel.get("mean_consumption", 0.0) / max(panel.get("per_capita_gdp", 1.0), 1.0)
    resource_signal = float(np.clip((resource_ratio - 0.70) / 0.30, 0.0, 1.0))
    targets = TaxTargets(
        income_tau=float(
            np.clip(
                params.income_tau_base
                + params.income_tau_gini * gini_signal
                + params.income_tau_time * time_signal
                + params.income_tau_late * late_signal
                + params.income_tau_resource * resource_signal,
                0.001,
                0.19,
            )
        ),
        income_xi=float(np.clip(params.income_xi_base + params.income_xi_gini * gini_signal + params.income_xi_time * time_signal + params.income_xi_late * late_signal, 0.001, 0.045)),
        wealth_tau=float(
            np.clip(
                params.wealth_tau_base
                + params.wealth_tau_gini * gini_signal
                + params.wealth_tau_time * time_signal
                + params.wealth_tau_late * late_signal
                + params.wealth_tau_resource * resource_signal,
                0.001,
                0.19,
            )
        ),
        wealth_xi=float(np.clip(params.wealth_xi_base + params.wealth_xi_gini * gini_signal + params.wealth_xi_time * time_signal + params.wealth_xi_late * late_signal, 0.001, 0.045)),
        government_spending=float(
            np.clip(
                params.spending_base
                + params.spending_gini * gini_signal
                + params.spending_time * time_signal
                + params.spending_gdp_gap * gdp_gap_signal
                + params.spending_late * late_signal
                + params.spending_resource * resource_signal,
                0.001,
                0.28,
            )
        ),
    )
    return tax_targets_to_action(targets)


def household_action(
    params: PolicyParams,
    private_obs: np.ndarray,
    rng: np.random.Generator,
    time_fraction: float = 0.0,
    gdp_gap_signal: float = 0.0,
    resource_signal: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    productivity = np.asarray(private_obs[:, 0], dtype=float)
    wealth = np.asarray(private_obs[:, 1], dtype=float)
    wealth_rank = rank01(wealth)
    prod_rank = rank01(productivity)
    liquidity = wealth <= np.percentile(wealth, 25)
    gids = group_ids(wealth_rank, prod_rank, liquidity)
    time_signal = float(np.clip(time_fraction, 0.0, 1.0))
    late_signal = float(np.clip((time_signal - LATE_PHASE_START) / LATE_PHASE_WIDTH, 0.0, 1.0))
    gdp_gap_signal = float(np.clip(gdp_gap_signal, 0.0, 1.0))
    resource_signal = float(np.clip(resource_signal, 0.0, 1.0))

    saving = (
        params.saving_base
        + params.saving_wealth * wealth_rank
        + params.saving_productivity * prod_rank
        + params.saving_liquidity * liquidity.astype(float)
        + params.saving_time * time_signal
        + params.saving_gdp_gap * gdp_gap_signal
        + params.saving_late * late_signal
        + params.saving_resource * resource_signal
    )
    labor = (
        params.labor_base
        + params.labor_wealth * wealth_rank
        + params.labor_productivity * prod_rank
        + params.labor_liquidity * liquidity.astype(float)
        + params.labor_time * time_signal
        + params.labor_gdp_gap * gdp_gap_signal
        + params.labor_late * late_signal
        + params.labor_resource * resource_signal
    )
    if params.noise > 0:
        saving = saving + rng.normal(0.0, params.noise, size=len(saving))
        labor = labor + rng.normal(0.0, params.noise, size=len(labor))
    saving = np.clip(saving, 0.78, 0.995)
    labor = np.clip(labor, 0.08, 0.99)

    raw_saving = 2.0 * ((saving - 0.5) / 0.5) - 1.0
    raw_labor = 2.0 * labor - 1.0
    actions = np.column_stack([raw_saving, raw_labor]).astype(np.float32)
    return np.clip(actions, -0.99, 0.99), gids


def raw_household_utility(env) -> np.ndarray:
    consumption = np.asarray(env.consumption, dtype=float).reshape(-1)
    consumption = np.maximum(consumption, 1e-6)
    working = np.asarray(env.workingHours, dtype=float).reshape(-1)
    return np.log(consumption) - (working**3) / 3.0


def run_episode(
    params: PolicyParams,
    config: str,
    n_households: int,
    task: str,
    seed: int,
    episode_length: int,
    collect: bool,
    normalize_productivity: bool = False,
    productivity_target: float | None = None,
    welfare_aggregation: str = "average",
) -> tuple[dict, list[dict], list[dict]]:
    debug(f"episode start seed={seed} horizon={episode_length} collect={collect}")
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(
        config=config,
        n_households=n_households,
        task=task,
        seed=seed,
        episode_length=episode_length,
        normalize_productivity=normalize_productivity,
        productivity_target=productivity_target,
    )
    with taxai_cwd():
        global_obs, private_obs = env.reset()
    debug(f"episode reset done seed={seed}")
    rows: list[dict] = []
    group_rows: list[dict] = []
    done = False
    step = 0
    previous_gdp = None
    sum_gov_reward = 0.0
    sum_mean_household_utility = 0.0
    sum_social_welfare = 0.0
    sum_per_capita_gdp = 0.0
    sum_wealth_gini = 0.0
    sum_income_gini = 0.0
    sum_saving = 0.0
    sum_labor = 0.0

    while not done:
        panel = economic_panel(env, previous_gdp)
        panel["time_fraction"] = float(step / max(1, episode_length))
        gdp_gap_signal = float(np.clip((POLICY_GDP_TARGET - panel["per_capita_gdp"]) / POLICY_GDP_TARGET, 0.0, 1.0))
        resource_ratio = panel.get("mean_consumption", 0.0) / max(panel["per_capita_gdp"], 1.0)
        resource_signal = float(np.clip((resource_ratio - 0.70) / 0.30, 0.0, 1.0))
        gov_action = government_action(params, panel)
        house_action, gids = household_action(params, private_obs, rng, panel["time_fraction"], gdp_gap_signal, resource_signal)
        action = {env.government.name: gov_action, env.households.name: house_action}
        with taxai_cwd():
            global_obs, private_obs, gov_reward, house_reward, done = env.step(action)
        previous_gdp = panel["per_capita_gdp"]
        step += 1
        if step == 1:
            debug(f"first step done seed={seed}")

        post_panel = economic_panel(env, previous_gdp)
        house_reward_arr = np.asarray(house_reward, dtype=float).reshape(-1)
        raw_utility = raw_household_utility(env)
        mean_utility = float(np.mean(raw_utility))
        social_welfare = float(np.sum(raw_utility))
        sum_gov_reward += float(gov_reward)
        sum_mean_household_utility += mean_utility
        sum_social_welfare += social_welfare
        sum_per_capita_gdp += float(post_panel["per_capita_gdp"])
        sum_wealth_gini += float(post_panel["wealth_gini"])
        sum_income_gini += float(post_panel["income_gini"])
        sum_saving += float(post_panel["mean_saving"])
        sum_labor += float(post_panel["mean_labor"])

        if collect:
            row = {
                "method": "Grouped mean-field Stackelberg",
                "env_variant": "major_minor_grouped_mean_field",
                "policy": "cem_grouped_stackelberg",
                "task": task,
                "seed": seed,
                "episode": 0,
                "step": step,
                "n_households": n_households,
                "n_groups": int(np.unique(gids).size),
                "gov_reward": float(gov_reward),
                "mean_household_utility": mean_utility,
                "social_welfare_step": social_welfare,
                "sigmoid_social_welfare_step": float(np.sum(house_reward_arr)),
                "sigmoid_mean_household_reward": float(np.mean(house_reward_arr)),
                "income_tau": float(env.government.tau),
                "income_xi": float(env.government.xi),
                "wealth_tau": float(env.government.tau_a),
                "wealth_xi": float(env.government.xi_a),
                "government_spending": float(env.Gt_prob),
                "done": bool(done),
            }
            row.update(post_panel)
            rows.append(row)

            wealth = np.asarray(env.households.at_next, dtype=float).reshape(-1)
            income = np.asarray(getattr(env, "post_income", env.income), dtype=float).reshape(-1)
            labor = np.asarray(env.ht, dtype=float).reshape(-1)
            consumption = np.asarray(env.consumption, dtype=float).reshape(-1)
            saving = np.asarray(env.saving_p, dtype=float).reshape(-1)
            tax = np.asarray(env.tax_array, dtype=float).reshape(-1)
            for gid in np.unique(gids):
                idx = gids == gid
                group_rows.append(
                    {
                        **{k: row[k] for k in ["method", "env_variant", "policy", "task", "seed", "episode", "step", "n_households"]},
                        "group_id": int(gid),
                        "group_size": int(np.sum(idx)),
                        "group_wealth": float(np.mean(wealth[idx])),
                        "group_income": float(np.mean(income[idx])),
                        "group_labor": float(np.mean(labor[idx])),
                        "group_consumption": float(np.mean(consumption[idx])),
                        "group_saving": float(np.mean(saving[idx])),
                        "group_tax": float(np.mean(tax[idx])),
                        "group_utility": float(np.mean(raw_utility[idx])),
                        "group_sigmoid_reward": float(np.mean(house_reward_arr[idx])),
                    }
                )

    if collect and rows:
            final_panel = rows[-1]
    else:
        final_panel = economic_panel(env, previous_gdp)

    denom = max(1, step)
    average_social_welfare = float(sum_social_welfare / denom)
    total_social_welfare = float(sum_social_welfare)
    reported_social_welfare = total_social_welfare if welfare_aggregation == "cumulative" else average_social_welfare
    metrics = {
        "years": step,
        "gov_reward": float(sum_gov_reward),
        "average_social_welfare": reported_social_welfare,
        "average_raw_social_welfare": average_social_welfare,
        "total_social_welfare": total_social_welfare,
        "mean_household_utility": float(sum_mean_household_utility / denom),
        "per_capita_gdp": float(sum_per_capita_gdp / denom),
        "final_per_capita_gdp": float(final_panel["per_capita_gdp"]),
        "wealth_gini": float(sum_wealth_gini / denom),
        "income_gini": float(sum_income_gini / denom),
        "mean_saving": float(sum_saving / denom),
        "mean_labor": float(sum_labor / denom),
        "completed": bool(step >= episode_length),
    }
    env.close()
    debug(f"episode done seed={seed} years={step} gdp={metrics['per_capita_gdp']}")
    return metrics, rows, group_rows


def score_metrics(metrics: dict, args: argparse.Namespace) -> float:
    avg_gdp = max(float(metrics["per_capita_gdp"]), 0.0)
    final_gdp = max(float(metrics["final_per_capita_gdp"]), 0.0)
    welfare = max(float(metrics.get("average_social_welfare", 0.0)), 0.0)
    survival = float(metrics["years"]) / max(1, args.train_episode_length)
    avg_gdp_ratio = avg_gdp / max(args.gdp_target, 1.0)
    final_gdp_ratio = final_gdp / max(args.gdp_target, 1.0)
    welfare_ratio = welfare / max(args.welfare_target, 1.0)
    target_bonus = 8.0 if metrics["completed"] and avg_gdp >= args.gdp_target and welfare >= args.welfare_target else 0.0
    completion_penalty = 40.0 * max(1.0 - survival, 0.0) + (20.0 if not metrics["completed"] else 0.0)
    gap_penalty = (
        9.0 * max(1.0 - avg_gdp_ratio, 0.0)
        + 4.0 * max(1.0 - final_gdp_ratio, 0.0)
        + 7.0 * max(1.0 - welfare_ratio, 0.0)
    )
    gdp_score = (
        4.0 * min(avg_gdp_ratio, 2.0)
        + 2.0 * min(final_gdp_ratio, 2.0)
        + 1.2 * np.log1p(avg_gdp / 1_000_000.0)
        + 0.8 * np.log1p(final_gdp / 1_000_000.0)
    )
    welfare_score = 5.0 * min(welfare_ratio, 2.0) + 0.4 * np.log1p(welfare / 100_000.0)
    survival_score = 2.5 * survival
    inequality_penalty = 0.35 * metrics["wealth_gini"] + 0.15 * metrics["income_gini"]
    return float(target_bonus + gdp_score + welfare_score + survival_score - gap_penalty - completion_penalty - inequality_penalty)


def seed_candidates(extra: list[PolicyParams] | None = None) -> list[PolicyParams]:
    candidates = list(extra or [])
    candidates.extend(
        [
        PolicyParams(),
        PolicyParams(
            income_tau_base=0.004,
            income_tau_gini=0.010,
            wealth_tau_base=0.002,
            wealth_tau_gini=0.006,
            spending_base=0.004,
            spending_gini=0.006,
            saving_base=0.935,
            saving_wealth=0.035,
            labor_base=0.800,
            labor_wealth=-0.025,
            labor_productivity=0.080,
            labor_liquidity=0.050,
            noise=0.003,
        ),
        PolicyParams(
            income_tau_base=0.018,
            income_tau_gini=0.035,
            wealth_tau_base=0.006,
            wealth_tau_gini=0.030,
            spending_base=0.015,
            spending_gini=0.035,
            saving_base=0.915,
            saving_wealth=0.050,
            labor_base=0.760,
            labor_wealth=-0.045,
            labor_productivity=0.100,
            labor_liquidity=0.050,
            noise=0.004,
        ),
        PolicyParams(
            income_tau_base=0.002,
            income_tau_gini=0.004,
            income_xi_base=0.001,
            income_xi_gini=0.001,
            wealth_tau_base=0.001,
            wealth_tau_gini=0.002,
            wealth_xi_base=0.001,
            wealth_xi_gini=0.001,
            spending_base=0.001,
            spending_gini=0.002,
            saving_base=0.975,
            saving_wealth=0.008,
            saving_productivity=0.002,
            saving_liquidity=-0.004,
            labor_base=0.965,
            labor_wealth=0.000,
            labor_productivity=0.020,
            labor_liquidity=0.015,
            noise=0.001,
        ),
        PolicyParams(
            income_tau_base=0.006,
            income_tau_gini=0.008,
            income_xi_base=0.002,
            income_xi_gini=0.002,
            wealth_tau_base=0.002,
            wealth_tau_gini=0.004,
            wealth_xi_base=0.001,
            wealth_xi_gini=0.002,
            spending_base=0.006,
            spending_gini=0.006,
            saving_base=0.955,
            saving_wealth=0.030,
            saving_productivity=0.020,
            saving_liquidity=-0.012,
            labor_base=0.930,
            labor_wealth=-0.015,
            labor_productivity=0.070,
            labor_liquidity=0.040,
            noise=0.002,
        ),
        PolicyParams(
            income_tau_base=0.002,
            income_tau_gini=0.06535050603032738,
            income_xi_base=0.006367188484781088,
            income_xi_gini=0.003216961215423359,
            wealth_tau_base=0.005976002284373375,
            wealth_tau_gini=0.013247296366021318,
            wealth_xi_base=0.0015787325970061617,
            wealth_xi_gini=0.006054521875517143,
            spending_base=0.024233330541830935,
            spending_gini=0.008566901186693036,
            saving_base=0.9365423328877978,
            saving_wealth=0.035041284136957826,
            saving_productivity=0.02214508553906692,
            saving_liquidity=-0.00973822940393037,
            labor_base=0.86,
            labor_wealth=-0.04757285088839209,
            labor_productivity=0.10580925874661676,
            labor_liquidity=0.058249155251980676,
            noise=0.006251356470799253,
        ),
        PolicyParams(
            income_tau_base=0.0051898303164753514,
            income_tau_gini=0.01834256572494483,
            income_xi_base=0.0038253147332668624,
            income_xi_gini=0.0,
            wealth_tau_base=0.005709709656038282,
            wealth_tau_gini=0.022453597795035758,
            wealth_xi_base=0.0032245409013125716,
            wealth_xi_gini=0.00148591525412302,
            spending_base=0.0020662568614904534,
            spending_gini=0.012895048765508878,
            saving_base=0.9712355267369502,
            saving_wealth=0.021198493507352797,
            saving_productivity=0.0001154209302231023,
            saving_liquidity=-0.006199224916898609,
            labor_base=0.9598689668647199,
            labor_wealth=-0.04669282427590677,
            labor_productivity=0.1063520288917782,
            labor_liquidity=0.016727048694917108,
            noise=0.0022475762367389924,
            spending_gdp_gap=-0.018,
            saving_gdp_gap=0.030,
            labor_gdp_gap=0.080,
            income_tau_late=-0.004,
            wealth_tau_late=-0.003,
            spending_late=-0.004,
            saving_late=-0.045,
            labor_late=-0.160,
        ),
        PolicyParams(
            income_tau_base=0.0051898303164753514,
            income_tau_gini=0.01834256572494483,
            income_xi_base=0.0038253147332668624,
            income_xi_gini=0.0,
            wealth_tau_base=0.005709709656038282,
            wealth_tau_gini=0.022453597795035758,
            wealth_xi_base=0.0032245409013125716,
            wealth_xi_gini=0.00148591525412302,
            spending_base=0.0020662568614904534,
            spending_gini=0.012895048765508878,
            saving_base=0.9712355267369502,
            saving_wealth=0.021198493507352797,
            saving_productivity=0.0001154209302231023,
            saving_liquidity=-0.006199224916898609,
            labor_base=0.9598689668647199,
            labor_wealth=-0.04669282427590677,
            labor_productivity=0.1063520288917782,
            labor_liquidity=0.016727048694917108,
            noise=0.0022475762367389924,
            spending_gdp_gap=-0.030,
            saving_gdp_gap=0.045,
            labor_gdp_gap=0.140,
            income_tau_late=0.006,
            wealth_tau_late=0.006,
            spending_late=0.006,
            saving_late=-0.020,
            labor_late=-0.080,
        ),
        PolicyParams(
            income_tau_base=0.004,
            income_tau_gini=0.012,
            income_xi_base=0.002,
            income_xi_gini=0.002,
            wealth_tau_base=0.002,
            wealth_tau_gini=0.008,
            wealth_xi_base=0.001,
            wealth_xi_gini=0.002,
            spending_base=0.004,
            spending_gini=0.006,
            saving_base=0.955,
            saving_wealth=0.030,
            saving_productivity=0.018,
            saving_liquidity=-0.010,
            labor_base=0.870,
            labor_wealth=-0.020,
            labor_productivity=0.100,
            labor_liquidity=0.035,
            noise=0.002,
            spending_gdp_gap=-0.020,
            saving_time=-0.025,
            saving_gdp_gap=0.035,
            labor_time=-0.080,
            labor_gdp_gap=0.120,
        ),
        PolicyParams(
            income_tau_base=0.006,
            income_tau_gini=0.020,
            income_xi_base=0.003,
            income_xi_gini=0.002,
            wealth_tau_base=0.003,
            wealth_tau_gini=0.014,
            wealth_xi_base=0.002,
            wealth_xi_gini=0.003,
            spending_base=0.006,
            spending_gini=0.010,
            saving_base=0.970,
            saving_wealth=0.020,
            saving_productivity=0.010,
            saving_liquidity=-0.008,
            labor_base=0.930,
            labor_wealth=-0.035,
            labor_productivity=0.120,
            labor_liquidity=0.025,
            noise=0.002,
            income_tau_time=-0.003,
            wealth_tau_time=-0.002,
            spending_time=-0.004,
            spending_gdp_gap=-0.015,
            saving_time=-0.040,
            saving_gdp_gap=0.030,
            labor_time=-0.140,
            labor_gdp_gap=0.170,
        ),
        PolicyParams(
            income_tau_base=0.003,
            income_tau_gini=0.010,
            income_xi_base=0.002,
            income_xi_gini=0.001,
            wealth_tau_base=0.001,
            wealth_tau_gini=0.006,
            wealth_xi_base=0.001,
            wealth_xi_gini=0.001,
            spending_base=0.003,
            spending_gini=0.004,
            saving_base=0.940,
            saving_wealth=0.025,
            saving_productivity=0.025,
            saving_liquidity=-0.015,
            labor_base=0.820,
            labor_wealth=-0.010,
            labor_productivity=0.150,
            labor_liquidity=0.045,
            noise=0.001,
            spending_gdp_gap=-0.025,
            saving_time=-0.010,
            saving_gdp_gap=0.055,
            labor_time=-0.035,
            labor_gdp_gap=0.210,
        ),
        PolicyParams(
            income_tau_base=0.002,
            income_tau_gini=0.000,
            income_xi_base=0.001,
            income_xi_gini=0.000,
            wealth_tau_base=0.001,
            wealth_tau_gini=0.000,
            wealth_xi_base=0.001,
            wealth_xi_gini=0.000,
            spending_base=0.001,
            spending_gini=0.000,
            saving_base=0.900,
            saving_wealth=0.000,
            saving_productivity=0.000,
            saving_liquidity=0.000,
            labor_base=0.900,
            labor_wealth=0.000,
            labor_productivity=0.000,
            labor_liquidity=0.000,
            noise=0.000,
        ),
        PolicyParams(
            income_tau_base=0.002,
            income_tau_gini=0.000,
            income_xi_base=0.001,
            income_xi_gini=0.000,
            wealth_tau_base=0.001,
            wealth_tau_gini=0.000,
            wealth_xi_base=0.001,
            wealth_xi_gini=0.000,
            spending_base=0.001,
            spending_gini=0.000,
            saving_base=0.995,
            saving_wealth=0.000,
            saving_productivity=0.000,
            saving_liquidity=0.000,
            labor_base=0.990,
            labor_wealth=0.000,
            labor_productivity=0.000,
            labor_liquidity=0.000,
            noise=0.000,
            income_tau_resource=0.080,
            wealth_tau_resource=0.100,
            spending_resource=-0.040,
            saving_resource=0.080,
            labor_resource=0.000,
        ),
        PolicyParams(
            income_tau_base=0.002,
            income_tau_gini=0.000,
            income_xi_base=0.001,
            income_xi_gini=0.000,
            wealth_tau_base=0.006,
            wealth_tau_gini=0.000,
            wealth_xi_base=0.001,
            wealth_xi_gini=0.000,
            spending_base=0.001,
            spending_gini=0.000,
            saving_base=0.995,
            saving_wealth=0.000,
            saving_productivity=0.000,
            saving_liquidity=0.020,
            labor_base=0.990,
            labor_wealth=0.000,
            labor_productivity=0.000,
            labor_liquidity=0.000,
            noise=0.000,
            income_tau_late=0.020,
            wealth_tau_late=0.090,
            income_tau_resource=0.040,
            wealth_tau_resource=0.080,
            spending_resource=-0.040,
            saving_resource=0.080,
            labor_resource=0.000,
        ),
        ]
    )
    return candidates


def sample_candidates(
    rng: np.random.Generator,
    mean: np.ndarray,
    std: np.ndarray,
    count: int,
    antithetic_sampling: bool,
) -> list[PolicyParams]:
    candidates = []
    while len(candidates) < count:
        noise = rng.normal(0.0, 1.0, size=len(mean))
        candidates.append(_vector_to_params(mean + noise * std))
        if antithetic_sampling and len(candidates) < count:
            candidates.append(_vector_to_params(mean - noise * std))
    return candidates


def average_metrics(metrics_list: list[dict]) -> dict:
    if not metrics_list:
        return {}
    averaged = {}
    for key in metrics_list[0]:
        values = [metrics[key] for metrics in metrics_list]
        if isinstance(values[0], (bool, np.bool_)):
            averaged[key] = bool(all(values))
        else:
            averaged[key] = float(np.mean(values))
    return averaged


def select_elites(evaluated: list[tuple[float, PolicyParams, dict]], args: argparse.Namespace) -> list[tuple[float, PolicyParams, dict]]:
    selected: list[tuple[float, PolicyParams, dict]] = []

    def add(items: list[tuple[float, PolicyParams, dict]]) -> None:
        seen = {_params_to_vector(params).round(12).tobytes() for _, params, _ in selected}
        for item in items:
            key = _params_to_vector(item[1]).round(12).tobytes()
            if key not in seen:
                selected.append(item)
                seen.add(key)

    by_score = sorted(evaluated, key=lambda item: item[0], reverse=True)
    completed = [item for item in evaluated if item[2].get("completed")]
    by_completed_gdp = sorted(completed, key=lambda item: item[2]["per_capita_gdp"], reverse=True)
    by_gdp = sorted(evaluated, key=lambda item: item[2]["per_capita_gdp"], reverse=True)
    by_welfare = sorted(evaluated, key=lambda item: item[2].get("average_social_welfare", 0.0), reverse=True)

    add(by_score[: max(1, args.elites)])
    add(by_completed_gdp[: args.diverse_elites])
    add(by_gdp[: args.diverse_elites])
    add(by_welfare[: args.diverse_elites])
    return selected[: max(1, args.elites + 3 * args.diverse_elites)]



def train(args: argparse.Namespace) -> tuple[PolicyParams, pd.DataFrame]:
    rng = np.random.default_rng(args.seed)
    warm_start = load_policy_params(args.warm_start_policy)
    stable_seed = load_policy_params(STABLE_POLICY)
    baseline = warm_start or PolicyParams()
    mean = _params_to_vector(baseline)
    param_ranges = np.array([hi - lo for lo, hi in PARAM_BOUNDS.values()], dtype=float)
    std = param_ranges * args.init_std_scale
    min_std = param_ranges * args.min_std_frac
    records = []
    best_params = baseline
    best_score = -np.inf

    for iteration in range(args.iterations):
        extra = [best_params]
        if warm_start is not None:
            extra.append(warm_start)
        if stable_seed is not None:
            extra.append(stable_seed)
        candidates = seed_candidates(extra) if iteration == 0 else extra
        target_count = max(args.candidates, len(candidates))
        candidates.extend(sample_candidates(rng, mean, std, max(0, target_count - len(candidates)), args.antithetic_sampling))
        evaluated = []
        for candidate_id, params in enumerate(candidates):
            repeated_metrics = []
            repeats = max(1, args.candidate_repeats)
            for repeat in range(repeats):
                metrics, _, _ = run_episode(
                    params=params,
                    config=args.config,
                    n_households=args.n_households,
                    task=args.task,
                    seed=args.seed + iteration * 100_000 + candidate_id * 1_000 + repeat,
                    episode_length=args.train_episode_length,
                    collect=False,
                    normalize_productivity=args.normalize_productivity,
                    productivity_target=args.productivity_target,
                    welfare_aggregation=args.welfare_aggregation,
                )
                repeated_metrics.append(metrics)
            metrics = average_metrics(repeated_metrics)
            score = score_metrics(metrics, args)
            record = {
                "iteration": iteration,
                "candidate": candidate_id,
                "candidate_repeats": repeats,
                "score": score,
                **metrics,
                **{f"param_{k}": v for k, v in asdict(params).items()},
            }
            records.append(record)
            evaluated.append((score, params, metrics))
            if score > best_score:
                best_score = score
                best_params = params

        evaluated.sort(key=lambda item: item[0], reverse=True)
        elites = select_elites(evaluated, args)
        elite_vectors = np.vstack([_params_to_vector(params) for _, params, _ in elites])
        elite_mean = elite_vectors.mean(axis=0)
        elite_std = np.maximum(elite_vectors.std(axis=0), std * args.std_decay)
        mean = args.cem_smoothing * mean + (1.0 - args.cem_smoothing) * elite_mean
        std = np.maximum(args.cem_smoothing * std + (1.0 - args.cem_smoothing) * elite_std, min_std)

    return best_params, pd.DataFrame(records)


def write_outputs(args: argparse.Namespace, best_params: PolicyParams, training_df: pd.DataFrame) -> dict:
    model_dir = args.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    args.training_output.parent.mkdir(parents=True, exist_ok=True)
    training_df.to_csv(args.training_output, index=False)

    metrics, rows, group_rows = run_episode(
        params=best_params,
        config=args.config,
        n_households=args.n_households,
        task=args.task,
        seed=args.eval_seed,
        episode_length=args.eval_episode_length,
        collect=True,
        normalize_productivity=args.normalize_productivity,
        productivity_target=args.productivity_target,
        welfare_aggregation=args.welfare_aggregation,
    )
    step_df = pd.DataFrame(rows)
    group_df = pd.DataFrame(group_rows)
    summary = {
        "method": "Grouped mean-field Stackelberg",
        "env_variant": "major_minor_grouped_mean_field_productivity_normalized"
        if args.normalize_productivity
        else "major_minor_grouped_mean_field",
        "policy": "cem_grouped_stackelberg",
        "task": args.task,
        "seed": args.eval_seed,
        "n_households": args.n_households,
        "n_groups": int(step_df["n_groups"].max()) if not step_df.empty else 0,
        **metrics,
        "gdp_target": args.gdp_target,
        "welfare_target": args.welfare_target,
        "welfare_aggregation": args.welfare_aggregation,
        "normalize_productivity": bool(args.normalize_productivity),
        "productivity_target": args.productivity_target,
        "gdp_target_met": bool(metrics["per_capita_gdp"] >= args.gdp_target),
        "final_gdp_target_met": bool(metrics["final_per_capita_gdp"] >= args.gdp_target),
        "welfare_target_met": bool(metrics["average_social_welfare"] >= args.welfare_target),
        "timestamp": int(time.time()),
    }
    summary_df = pd.DataFrame([summary])
    step_df.to_csv(args.step_output, index=False)
    group_df.to_csv(args.group_output, index=False)
    summary_df.to_csv(args.summary_output, index=False)

    payload = {
        "policy": "cem_grouped_stackelberg",
        "description": "Grouped major-minor mean-field Stackelberg policy for large-N TaxAI.",
        "params": asdict(best_params),
        "summary": summary,
        "outputs": {
            "training": str(args.training_output),
            "steps": str(args.step_output),
            "groups": str(args.group_output),
            "summary": str(args.summary_output),
        },
    }
    (model_dir / "best_policy.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grouped mean-field Stackelberg runner for large-N TaxAI.")
    parser.add_argument("--config", default="default")
    parser.add_argument("--task", default="gdp_gini")
    parser.add_argument("--n-households", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--eval-seed", type=int, default=29)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--elites", type=int, default=8)
    parser.add_argument("--diverse-elites", type=int, default=3)
    parser.add_argument("--candidate-repeats", type=int, default=1)
    parser.add_argument("--train-episode-length", type=int, default=300)
    parser.add_argument("--eval-episode-length", type=int, default=300)
    parser.add_argument("--gdp-target", type=float, default=10_000_000.0)
    parser.add_argument("--welfare-target", type=float, default=200_000.0)
    parser.add_argument("--warm-start-policy", type=Path, default=HIGH_GROWTH_POLICY)
    parser.add_argument("--normalize-productivity", action="store_true")
    parser.add_argument("--productivity-target", type=float, default=None)
    parser.add_argument("--welfare-aggregation", choices=["average", "cumulative"], default="average")
    parser.add_argument("--init-std-scale", type=float, default=0.24)
    parser.add_argument("--min-std-frac", type=float, default=0.015)
    parser.add_argument("--std-decay", type=float, default=0.70)
    parser.add_argument("--cem-smoothing", type=float, default=0.20)
    parser.add_argument("--no-antithetic-sampling", dest="antithetic_sampling", action="store_false")
    parser.add_argument("--model-dir", type=Path, default=STACKELBERG_MODEL_DIR)
    parser.add_argument("--training-output", type=Path, default=STACKELBERG_RESULTS_DIR / "grouped_stackelberg_training_cem300_10000.csv")
    parser.add_argument("--step-output", type=Path, default=STACKELBERG_RESULTS_DIR / "grouped_stackelberg_step_metrics_cem300_10000.csv")
    parser.add_argument("--group-output", type=Path, default=STACKELBERG_RESULTS_DIR / "grouped_stackelberg_group_metrics_cem300_10000.csv")
    parser.add_argument("--summary-output", type=Path, default=STACKELBERG_RESULTS_DIR / "grouped_stackelberg_metrics_cem300_10000.csv")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    STACKELBERG_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    if args.verbose:
        faulthandler.dump_traceback_later(30, repeat=False)
    set_global_seed(args.seed)
    best_params, training_df = train(args)
    summary = write_outputs(args, best_params, training_df)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
