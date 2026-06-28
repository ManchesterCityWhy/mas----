from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .common import RESULTS_DIR, add_taxai_to_path, ensure_dirs, load_config, set_global_seed, taxai_cwd
from .env_extensions import EnhancedObservationSociety
from .policies import POLICY_NAMES, fixed_policy_action


add_taxai_to_path()
from env.env_core import economic_society  # noqa: E402


ActionFn = Callable[[object, np.ndarray, np.ndarray, np.random.Generator], dict]


def make_env(env_variant: str, config: str, n_households: int, task: str, seed: int):
    cfg = load_config(config=config, n_households=n_households, task=task, seed=seed)
    env_cls = EnhancedObservationSociety if env_variant == "enhanced_obs" else economic_society
    with taxai_cwd():
        env = env_cls(cfg.Environment)
    return env


def _group_indices(wealth: np.ndarray):
    n = len(wealth)
    order = np.argsort(wealth)[::-1]
    top_end = max(1, int(0.1 * n))
    mid_end = max(top_end + 1, int(0.5 * n))
    return {
        "top10": order[:top_end],
        "middle40": order[top_end:mid_end],
        "bottom50": order[mid_end:],
    }


def _mean(values: np.ndarray, indices) -> float:
    if len(indices) == 0:
        return float("nan")
    return float(np.mean(np.asarray(values)[indices]))


def collect_rows(
    method: str,
    env_variant: str,
    policy_name: str,
    action_fn: ActionFn,
    config: str = "fast",
    n_households: int = 10,
    task: str = "gdp_gini",
    seed: int = 2,
    episodes: int = 4,
) -> tuple[list[dict], list[dict]]:
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    with taxai_cwd():
        env = make_env(env_variant, config, n_households, task, seed)

    step_rows: list[dict] = []
    group_rows: list[dict] = []

    for episode in range(episodes):
        with taxai_cwd():
            global_obs, private_obs = env.reset()
        done = False
        step = 0
        while not done:
            action = action_fn(env, global_obs, private_obs, rng)
            with taxai_cwd():
                next_global_obs, next_private_obs, gov_reward, house_reward, done = env.step(action)
            step += 1

            house_reward = np.asarray(house_reward, dtype=float).reshape(-1)
            wealth = np.asarray(env.households.at_next, dtype=float).reshape(-1)
            income = np.asarray(env.post_income, dtype=float).reshape(-1)
            tax = np.asarray(env.tax_array, dtype=float).reshape(-1)
            labor = np.asarray(env.households.e * env.ht, dtype=float).reshape(-1)
            consumption = np.asarray(env.consumption, dtype=float).reshape(-1)
            saving = np.asarray(env.saving_p, dtype=float).reshape(-1)

            base = {
                "method": method,
                "env_variant": env_variant,
                "policy": policy_name,
                "task": task,
                "seed": seed,
                "episode": episode,
                "step": step,
                "n_households": n_households,
                "gov_reward": float(gov_reward),
                "mean_household_utility": float(np.mean(house_reward)),
                "social_welfare_step": float(np.sum(house_reward)),
                "per_capita_gdp": float(env.per_household_gdp),
                "income_gini": float(env.income_gini),
                "wealth_gini": float(env.wealth_gini),
                "mean_tax": float(np.mean(tax)),
                "mean_income": float(np.mean(income)),
                "mean_wealth": float(np.mean(wealth)),
                "mean_labor": float(np.mean(labor)),
                "mean_consumption": float(np.mean(consumption)),
                "mean_saving": float(np.mean(saving)),
                "income_tau": float(env.government.tau),
                "income_xi": float(env.government.xi),
                "wealth_tau": float(env.government.tau_a),
                "wealth_xi": float(env.government.xi_a),
                "government_spending": float(env.Gt_prob),
                "done": bool(done),
            }
            base.update(
                {
                    "GDP": base["per_capita_gdp"],
                    "welfare": base["mean_household_utility"],
                    "Gini": base["wealth_gini"],
                    "tax": base["mean_tax"],
                    "labor": base["mean_labor"],
                    "consumption": base["mean_consumption"],
                    "saving": base["mean_saving"],
                }
            )
            step_rows.append(base)

            for group_name, idx in _group_indices(wealth).items():
                row = dict(base)
                row.update(
                    {
                        "group": group_name,
                        "group_tax": _mean(tax, idx),
                        "group_income": _mean(income, idx),
                        "group_wealth": _mean(wealth, idx),
                        "group_labor": _mean(labor, idx),
                        "group_consumption": _mean(consumption, idx),
                        "group_saving": _mean(saving, idx),
                        "group_utility": _mean(house_reward, idx),
                    }
                )
                group_rows.append(row)

            global_obs = next_global_obs
            private_obs = next_private_obs

    return step_rows, group_rows


def summarize_steps(step_df: pd.DataFrame) -> pd.DataFrame:
    if step_df.empty:
        return step_df
    episode_df = (
        step_df.groupby(["method", "env_variant", "policy", "task", "seed", "episode"], as_index=False)
        .agg(
            years=("step", "max"),
            gov_reward=("gov_reward", "sum"),
            average_social_welfare=("mean_household_utility", "sum"),
            total_social_welfare=("social_welfare_step", "sum"),
            per_capita_gdp=("per_capita_gdp", "mean"),
            income_gini=("income_gini", "mean"),
            wealth_gini=("wealth_gini", "mean"),
            mean_tax=("mean_tax", "mean"),
            mean_income=("mean_income", "mean"),
            mean_wealth=("mean_wealth", "mean"),
            mean_labor=("mean_labor", "mean"),
            mean_consumption=("mean_consumption", "mean"),
            mean_saving=("mean_saving", "mean"),
            final_income_tau=("income_tau", "last"),
            final_wealth_tau=("wealth_tau", "last"),
            final_government_spending=("government_spending", "last"),
        )
    )
    summary = (
        episode_df.groupby(["method", "env_variant", "policy", "task"], as_index=False)
        .agg(
            years=("years", "mean"),
            years_std=("years", "std"),
            gov_reward=("gov_reward", "mean"),
            average_social_welfare=("average_social_welfare", "mean"),
            average_social_welfare_std=("average_social_welfare", "std"),
            total_social_welfare=("total_social_welfare", "mean"),
            per_capita_gdp=("per_capita_gdp", "mean"),
            income_gini=("income_gini", "mean"),
            wealth_gini=("wealth_gini", "mean"),
            mean_tax=("mean_tax", "mean"),
            mean_income=("mean_income", "mean"),
            mean_wealth=("mean_wealth", "mean"),
            mean_labor=("mean_labor", "mean"),
            mean_consumption=("mean_consumption", "mean"),
            mean_saving=("mean_saving", "mean"),
            final_income_tau=("final_income_tau", "mean"),
            final_wealth_tau=("final_wealth_tau", "mean"),
            final_government_spending=("final_government_spending", "mean"),
        )
        .sort_values(["average_social_welfare", "per_capita_gdp"], ascending=[False, False])
    )
    summary["seed"] = "mean_2_3_5"
    summary["episode"] = "mean"
    summary["step"] = summary["years"]
    summary["GDP"] = summary["per_capita_gdp"]
    summary["welfare"] = summary["average_social_welfare"]
    summary["Gini"] = summary["wealth_gini"]
    summary["tax"] = summary["mean_tax"]
    summary["labor"] = summary["mean_labor"]
    summary["consumption"] = summary["mean_consumption"]
    summary["saving"] = summary["mean_saving"]
    return summary


def evaluate_fixed_policies(args: argparse.Namespace) -> None:
    ensure_dirs()
    all_steps: list[dict] = []
    all_groups: list[dict] = []

    policy_specs = [(name, "original") for name in POLICY_NAMES if name != "gini_responsive_tax"]
    policy_specs.append(("gini_responsive_tax", "enhanced_obs"))

    for policy_name, env_variant in policy_specs:
        method = "Enhanced responsive policy" if env_variant == "enhanced_obs" else f"Heuristic {policy_name}"
        for seed in args.seeds:
            action_fn = lambda env, g, p, rng, name=policy_name: fixed_policy_action(name, env, g, p, rng)
            steps, groups = collect_rows(
                method=method,
                env_variant=env_variant,
                policy_name=policy_name,
                action_fn=action_fn,
                config=args.config,
                n_households=args.n_households,
                task=args.task,
                seed=seed,
                episodes=args.episodes,
            )
            all_steps.extend(steps)
            all_groups.extend(groups)

    step_df = pd.DataFrame(all_steps)
    group_df = pd.DataFrame(all_groups)
    summary_df = summarize_steps(step_df)

    step_df.to_csv(args.step_output, index=False)
    group_df.to_csv(args.group_output, index=False)
    summary_df.to_csv(args.summary_output, index=False)
    print(f"wrote {args.step_output}")
    print(f"wrote {args.group_output}")
    print(f"wrote {args.summary_output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate fixed and heuristic TaxAI tax policies.")
    parser.add_argument("--config", default="fast")
    parser.add_argument("--task", default="gdp_gini")
    parser.add_argument("--n-households", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 5])
    parser.add_argument("--step-output", type=Path, default=RESULTS_DIR / "policy_step_metrics.csv")
    parser.add_argument("--group-output", type=Path, default=RESULTS_DIR / "group_metrics.csv")
    parser.add_argument("--summary-output", type=Path, default=RESULTS_DIR / "final_metrics.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evaluate_fixed_policies(args)


if __name__ == "__main__":
    main()
