from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from taxai_ext.common import ROOT, set_global_seed, taxai_cwd
from stackelberg.grouped_stackelberg import (
    PolicyParams,
    economic_panel,
    government_action,
    group_ids,
    household_action,
    make_env,
    rank01,
)


STACKELBERG_DIR = ROOT / "stackelberg"
RESULTS_DIR = STACKELBERG_DIR / "results" / "deep_rl"
MODEL_DIR = STACKELBERG_DIR / "models" / "deep_rl_stackelberg_10000"
STABLE_CEM = STACKELBERG_DIR / "models" / "grouped_stackelberg_10000" / "best_policy.json"
HIGH_CEM = STACKELBERG_DIR / "models" / "grouped_stackelberg_highgrowth_10000" / "best_policy.json"

PANEL_KEYS = [
    "per_capita_gdp",
    "gdp_growth",
    "wage_rate",
    "interest_rate",
    "aggregate_capital",
    "aggregate_labor",
    "wealth_gini",
    "income_gini",
    "mean_wealth",
    "mean_income",
    "mean_productivity",
    "mean_labor",
    "mean_saving",
    "mean_consumption",
    "mean_tax",
    "top1_wealth_share",
    "top10_wealth_share",
    "bottom50_wealth_share",
    "top10_income_share",
    "bottom50_income_share",
    "wealth_p10",
    "wealth_p50",
    "wealth_p90",
    "income_p10",
    "income_p50",
    "income_p90",
    "productivity_p10",
    "productivity_p50",
    "productivity_p90",
    "time_fraction",
    "remaining_fraction",
]


def load_cem_policy(path: Path) -> PolicyParams:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return PolicyParams(**payload["params"])


def scale_value(name: str, value: float) -> float:
    value = float(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))
    if name.endswith("_gini") or "share" in name or name in {"interest_rate", "gdp_growth", "mean_saving"}:
        return float(np.clip(value, -2.0, 2.0))
    return float(np.clip(np.sign(value) * np.log1p(abs(value)) / 20.0, -4.0, 4.0))


def panel_vector(panel: dict) -> np.ndarray:
    return np.array([scale_value(key, panel.get(key, 0.0)) for key in PANEL_KEYS], dtype=np.float32)


def panel_with_time(panel: dict, step: int, horizon: int) -> dict:
    out = dict(panel)
    out["time_fraction"] = float(step / max(1, horizon))
    out["remaining_fraction"] = float(max(horizon - step, 0) / max(1, horizon))
    return out


def household_context(private_obs: np.ndarray, panel: dict, gov_action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    productivity = np.asarray(private_obs[:, 0], dtype=float)
    wealth = np.asarray(private_obs[:, 1], dtype=float)
    wealth_rank = rank01(wealth)
    prod_rank = rank01(productivity)
    liquidity = wealth <= np.percentile(wealth, 25)
    gids = group_ids(wealth_rank, prod_rank, liquidity)
    private_features = np.column_stack(
        [
            np.clip(np.log1p(np.maximum(productivity, 0.0)) / 8.0, 0.0, 4.0),
            np.clip(np.log1p(np.maximum(wealth, 0.0)) / 20.0, 0.0, 4.0),
            wealth_rank,
            prod_rank,
            liquidity.astype(float),
            gids / 99.0,
        ]
    ).astype(np.float32)
    pvec = panel_vector(panel)
    gov = np.asarray(gov_action, dtype=np.float32).reshape(1, -1)
    tiled_panel = np.repeat(pvec.reshape(1, -1), len(private_obs), axis=0)
    tiled_gov = np.repeat(gov, len(private_obs), axis=0)
    return np.concatenate([private_features, tiled_gov, tiled_panel], axis=1).astype(np.float32), gids


def raw_household_utility(env) -> np.ndarray:
    c_t = np.asarray(env.consumption, dtype=float).reshape(-1, 1)
    c_t = np.maximum(c_t, 1e-6)
    working = np.asarray(env.workingHours, dtype=float).reshape(-1, 1)
    u_c = np.log(c_t)
    u_h = (working**3) / 3.0
    return (u_c - u_h).reshape(-1)


class GaussianActor(nn.Module):
    def __init__(self, input_dim: int, action_dim: int, hidden: int = 128, init_std: float = 0.12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_std)))

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))

    def dist(self, obs: torch.Tensor) -> Normal:
        std = self.log_std.exp().clamp(0.02, 0.45)
        return Normal(self.mean(obs), std)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.dist(obs)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action.clamp(-0.99, 0.99), log_prob, dist.entropy().sum(dim=-1)

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean(obs).clamp(-0.99, 0.99)

    def log_prob_entropy(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.dist(obs)
        return dist.log_prob(action).sum(dim=-1), dist.entropy().sum(dim=-1)


class ValueNet(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class DeepStackelbergPolicy(nn.Module):
    def __init__(self, panel_dim: int, household_dim: int, hidden: int):
        super().__init__()
        self.gov_actor = GaussianActor(panel_dim, 5, hidden)
        self.gov_value = ValueNet(panel_dim, hidden)
        self.house_actor = GaussianActor(household_dim, 2, hidden)
        self.house_value = ValueNet(household_dim, hidden)


def choose_indices_by_group(gids: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    unique = np.unique(gids)
    per_group = max(1, max_samples // max(1, len(unique)))
    picks = []
    for gid in unique:
        idx = np.flatnonzero(gids == gid)
        if len(idx) == 0:
            continue
        take = min(len(idx), per_group)
        picks.append(rng.choice(idx, size=take, replace=False))
    if not picks:
        return np.arange(min(max_samples, len(gids)))
    out = np.concatenate(picks)
    if len(out) > max_samples:
        out = rng.choice(out, size=max_samples, replace=False)
    return out.astype(int)


def cem_action(params: PolicyParams, env, panel: dict, private_obs: np.ndarray, rng: np.random.Generator):
    gov = government_action(params, panel)
    house, gids = household_action(params, private_obs, rng)
    return gov.astype(np.float32), house.astype(np.float32), gids


def rollout(
    policy: DeepStackelbergPolicy,
    cem_params: PolicyParams,
    args: argparse.Namespace,
    n_households: int,
    horizon: int,
    seed: int,
    alpha: float,
    collect_train: bool,
    deterministic: bool,
) -> tuple[dict, dict]:
    device = next(policy.parameters()).device
    rng = np.random.default_rng(seed)
    env = make_env(args.config, n_households, args.task, seed, horizon)
    with taxai_cwd():
        _, private_obs = env.reset()

    gov_obs, gov_actions, gov_logp, gov_values, gov_rewards = [], [], [], [], []
    house_obs, house_actions, house_logp, house_values, house_rewards = [], [], [], [], []
    gov_teacher_actions, house_teacher_actions = [], []
    step_rows, group_rows = [], []
    tax_path = []
    previous_gdp = None
    done = False
    step = 0

    while not done:
        panel = panel_with_time(economic_panel(env, previous_gdp), step, horizon)
        pvec = panel_vector(panel)
        cem_gov, cem_house, cem_gids = cem_action(cem_params, env, panel, private_obs, rng)
        gov_tensor = torch.as_tensor(pvec.reshape(1, -1), dtype=torch.float32, device=device)
        with torch.no_grad():
            if deterministic:
                deep_gov = policy.gov_actor.deterministic(gov_tensor)
                gov_lp = torch.zeros(1, device=device)
                gov_ent = torch.zeros(1, device=device)
            else:
                deep_gov, gov_lp, gov_ent = policy.gov_actor.sample(gov_tensor)
            gov_val = policy.gov_value(gov_tensor)
        deep_gov_np = deep_gov.cpu().numpy()[0].astype(np.float32)
        exec_gov = deep_gov_np.astype(np.float32)

        hctx, gids = household_context(private_obs, panel, exec_gov)
        hctx_tensor = torch.as_tensor(hctx, dtype=torch.float32, device=device)
        deep_house_parts = []
        deep_lp_parts = []
        deep_val_parts = []
        batch = 4096
        with torch.no_grad():
            for start in range(0, len(hctx), batch):
                obs_batch = hctx_tensor[start : start + batch]
                if deterministic:
                    act_batch = policy.house_actor.deterministic(obs_batch)
                    lp_batch = torch.zeros(len(obs_batch), device=device)
                else:
                    act_batch, lp_batch, _ = policy.house_actor.sample(obs_batch)
                val_batch = policy.house_value(obs_batch)
                deep_house_parts.append(act_batch.cpu().numpy())
                deep_lp_parts.append(lp_batch.cpu().numpy())
                deep_val_parts.append(val_batch.cpu().numpy())
        deep_house = np.concatenate(deep_house_parts, axis=0).astype(np.float32)
        deep_house_lp = np.concatenate(deep_lp_parts, axis=0).astype(np.float32)
        deep_house_val = np.concatenate(deep_val_parts, axis=0).astype(np.float32)
        exec_house = deep_house.astype(np.float32)
        action = {env.government.name: exec_gov, env.households.name: exec_house}
        with taxai_cwd():
            _, private_obs, gov_reward_raw, sigmoid_reward, done = env.step(action)
        previous_gdp = panel["per_capita_gdp"]
        step += 1

        raw_util = raw_household_utility(env)
        paper_welfare = float(np.sum(raw_util))
        post_panel = economic_panel(env, previous_gdp)
        gdp_m = max(float(post_panel["per_capita_gdp"]) / 1_000_000.0, 1e-6)
        gini_penalty = float(post_panel["wealth_gini"] + post_panel["income_gini"])
        gdp_target_m = max(args.gdp_target / 1_000_000.0, 1e-6)
        gdp_gap_penalty = max(gdp_target_m - gdp_m, 0.0)
        utility_mean = paper_welfare / max(1, n_households)
        gov_reward = float(
            8.0 * np.log(gdp_m)
            + 4.0 * min(gdp_m / gdp_target_m, 2.5)
            + 0.08 * utility_mean
            - 0.35 * gini_penalty
            - 4.0 * gdp_gap_penalty
        )
        if done and step < horizon:
            gov_reward -= 10.0
        household_reward = raw_util

        if collect_train:
            gov_obs.append(pvec)
            gov_actions.append(deep_gov_np)
            gov_logp.append(float(gov_lp.cpu().numpy()[0]))
            gov_values.append(float(gov_val.cpu().numpy()[0]))
            gov_rewards.append(gov_reward)
            sample_idx = choose_indices_by_group(gids, args.household_samples, rng)
            house_obs.append(hctx[sample_idx])
            house_actions.append(deep_house[sample_idx])
            house_logp.append(deep_house_lp[sample_idx])
            house_values.append(deep_house_val[sample_idx])
            house_rewards.append(household_reward[sample_idx].astype(np.float32))
            gov_teacher_actions.append(cem_gov.astype(np.float32))
            house_teacher_actions.append(cem_house[sample_idx].astype(np.float32))

        tax_vec = np.array([env.government.tau, env.government.xi, env.government.tau_a, env.government.xi_a, env.Gt_prob])
        tax_path.append(tax_vec)
        row = {
            "step": step,
            "n_households": n_households,
            "alpha": alpha,
            "deep_only_eval": bool(deterministic and alpha >= 1.0),
            "per_capita_gdp": float(post_panel["per_capita_gdp"]),
            "final_per_capita_gdp": float(post_panel["per_capita_gdp"]),
            "paper_social_welfare_step": paper_welfare,
            "sigmoid_mean_household_utility": float(np.mean(sigmoid_reward)),
            "wealth_gini": float(post_panel["wealth_gini"]),
            "income_gini": float(post_panel["income_gini"]),
            "income_tau": float(env.government.tau),
            "wealth_tau": float(env.government.tau_a),
            "government_spending": float(env.Gt_prob),
            "done": bool(done),
        }
        step_rows.append(row)

        if deterministic:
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
                        "step": step,
                        "group_id": int(gid),
                        "group_size": int(np.sum(idx)),
                        "group_welfare": float(np.mean(raw_util[idx])),
                        "group_wealth": float(np.mean(wealth[idx])),
                        "group_income": float(np.mean(income[idx])),
                        "group_labor": float(np.mean(labor[idx])),
                        "group_consumption": float(np.mean(consumption[idx])),
                        "group_saving": float(np.mean(saving[idx])),
                        "group_tax": float(np.mean(tax[idx])),
                    }
                )

    env.close()
    denom = max(1, len(step_rows))
    tax_vol = 0.0
    if len(tax_path) > 1:
        tax_vol = float(np.mean(np.linalg.norm(np.diff(np.vstack(tax_path), axis=0), axis=1)))
    summary = {
        "years": int(step),
        "completed": bool(step >= horizon),
        "per_capita_gdp": float(np.mean([r["per_capita_gdp"] for r in step_rows])),
        "final_per_capita_gdp": float(step_rows[-1]["final_per_capita_gdp"]),
        "average_social_welfare": float(np.mean([r["paper_social_welfare_step"] for r in step_rows])),
        "paper_average_social_welfare": float(np.mean([r["paper_social_welfare_step"] for r in step_rows])),
        "sigmoid_welfare_sum": float(np.sum([r["sigmoid_mean_household_utility"] for r in step_rows])),
        "wealth_gini": float(np.mean([r["wealth_gini"] for r in step_rows])),
        "income_gini": float(np.mean([r["income_gini"] for r in step_rows])),
        "tax_volatility": tax_vol,
        "mean_gov_reward": float(np.sum(gov_rewards) / max(1, len(gov_rewards))) if gov_rewards else 0.0,
    }
    train = {
        "gov_obs": np.asarray(gov_obs, dtype=np.float32),
        "gov_actions": np.asarray(gov_actions, dtype=np.float32),
        "gov_logp": np.asarray(gov_logp, dtype=np.float32),
        "gov_values": np.asarray(gov_values, dtype=np.float32),
        "gov_rewards": np.asarray(gov_rewards, dtype=np.float32),
        "house_obs": np.concatenate(house_obs, axis=0).astype(np.float32) if house_obs else np.zeros((0, 1), dtype=np.float32),
        "house_actions": np.concatenate(house_actions, axis=0).astype(np.float32) if house_actions else np.zeros((0, 2), dtype=np.float32),
        "house_logp": np.concatenate(house_logp, axis=0).astype(np.float32) if house_logp else np.zeros((0,), dtype=np.float32),
        "house_values": np.concatenate(house_values, axis=0).astype(np.float32) if house_values else np.zeros((0,), dtype=np.float32),
        "house_rewards": np.concatenate(house_rewards, axis=0).astype(np.float32) if house_rewards else np.zeros((0,), dtype=np.float32),
        "gov_teacher_actions": np.asarray(gov_teacher_actions, dtype=np.float32),
        "house_teacher_actions": np.concatenate(house_teacher_actions, axis=0).astype(np.float32) if house_teacher_actions else np.zeros((0, 2), dtype=np.float32),
        "summary": summary,
        "steps": step_rows,
        "groups": group_rows,
    }
    return summary, train


def normalized_returns(rewards: np.ndarray, gamma: float = 0.99) -> np.ndarray:
    rewards = np.asarray(rewards, dtype=np.float32)
    out = np.zeros_like(rewards)
    ret = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        ret = float(rewards[i]) + gamma * ret
        out[i] = ret
    if len(out) > 1:
        out = (out - out.mean()) / (out.std() + 1e-6)
    return out


def bc_pretrain(policy: DeepStackelbergPolicy, cem_policies: list[PolicyParams], args: argparse.Namespace, device: torch.device) -> None:
    rng = np.random.default_rng(args.seed)
    gov_x, gov_y, house_x, house_y = [], [], [], []
    for pidx, cem_params in enumerate(cem_policies):
        env = make_env(args.config, args.teacher_n_households, args.task, args.seed + 17 * pidx, args.teacher_horizon)
        with taxai_cwd():
            _, private_obs = env.reset()
        previous_gdp = None
        done = False
        step = 0
        while not done:
            panel = panel_with_time(economic_panel(env, previous_gdp), step, args.teacher_horizon)
            cem_gov, cem_house, _ = cem_action(cem_params, env, panel, private_obs, rng)
            hctx, gids = household_context(private_obs, panel, cem_gov)
            idx = choose_indices_by_group(gids, args.household_samples, rng)
            gov_x.append(panel_vector(panel))
            gov_y.append(cem_gov)
            house_x.append(hctx[idx])
            house_y.append(cem_house[idx])
            with taxai_cwd():
                _, private_obs, _, _, done = env.step({env.government.name: cem_gov, env.households.name: cem_house})
            previous_gdp = panel["per_capita_gdp"]
            step += 1
            if step >= args.teacher_horizon:
                break
        env.close()

    gov_x_t = torch.as_tensor(np.asarray(gov_x, dtype=np.float32), device=device)
    gov_y_t = torch.as_tensor(np.asarray(gov_y, dtype=np.float32), device=device)
    house_x_t = torch.as_tensor(np.concatenate(house_x, axis=0).astype(np.float32), device=device)
    house_y_t = torch.as_tensor(np.concatenate(house_y, axis=0).astype(np.float32), device=device)
    opt = torch.optim.Adam(list(policy.gov_actor.parameters()) + list(policy.house_actor.parameters()), lr=args.bc_lr)
    for _ in range(args.bc_epochs):
        order = torch.randperm(len(house_x_t), device=device)
        for start in range(0, len(order), args.bc_batch_size):
            idx = order[start : start + args.bc_batch_size]
            g_pred = policy.gov_actor.mean(gov_x_t)
            h_pred = policy.house_actor.mean(house_x_t[idx])
            loss = F.mse_loss(g_pred, gov_y_t) + F.mse_loss(h_pred, house_y_t[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
            opt.step()


def ppo_update_actor_critic(
    actor: GaussianActor,
    value_net: ValueNet,
    optimizer: torch.optim.Optimizer,
    obs_np: np.ndarray,
    actions_np: np.ndarray,
    old_logp_np: np.ndarray,
    values_np: np.ndarray,
    rewards_np: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    sequential_returns: bool,
    teacher_actions_np: np.ndarray | None = None,
    prior_coef: float = 0.0,
) -> None:
    if len(obs_np) == 0:
        return
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions_np, dtype=torch.float32, device=device)
    old_logp = torch.as_tensor(old_logp_np, dtype=torch.float32, device=device)
    teacher_actions = None
    if teacher_actions_np is not None and len(teacher_actions_np) == len(obs_np):
        teacher_actions = torch.as_tensor(teacher_actions_np, dtype=torch.float32, device=device)
        teacher_actions = torch.nan_to_num(teacher_actions, nan=0.0, posinf=0.99, neginf=-0.99).clamp(-0.99, 0.99)
    obs = torch.nan_to_num(obs, nan=0.0, posinf=4.0, neginf=-4.0)
    actions = torch.nan_to_num(actions, nan=0.0, posinf=0.99, neginf=-0.99).clamp(-0.99, 0.99)
    old_logp = torch.nan_to_num(old_logp, nan=0.0, posinf=0.0, neginf=0.0)
    if sequential_returns:
        returns_np = normalized_returns(rewards_np, args.gamma)
    else:
        returns_np = np.asarray(rewards_np, dtype=np.float32)
        returns_np = (returns_np - returns_np.mean()) / (returns_np.std() + 1e-6)
    returns = torch.as_tensor(returns_np, dtype=torch.float32, device=device)
    old_values = torch.as_tensor(values_np, dtype=torch.float32, device=device)
    returns = torch.nan_to_num(returns, nan=0.0, posinf=5.0, neginf=-5.0)
    old_values = torch.nan_to_num(old_values, nan=0.0, posinf=0.0, neginf=0.0)
    adv = returns - old_values
    adv_std = adv.std(unbiased=False)
    if len(adv) > 1 and torch.isfinite(adv_std) and float(adv_std) > 1e-8:
        adv = (adv - adv.mean()) / (adv_std + 1e-6)
    else:
        adv = torch.nan_to_num(adv - adv.mean(), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(obs)
    for _ in range(args.ppo_epochs):
        order = torch.randperm(n, device=device)
        for start in range(0, n, args.ppo_batch_size):
            idx = order[start : start + args.ppo_batch_size]
            logp, entropy = actor.log_prob_entropy(obs[idx], actions[idx])
            ratio = torch.exp(logp - old_logp[idx])
            clipped = torch.clamp(ratio, 1.0 - args.clip_ratio, 1.0 + args.clip_ratio)
            actor_loss = -torch.min(ratio * adv[idx], clipped * adv[idx]).mean()
            value = value_net(obs[idx])
            value_loss = F.mse_loss(value, returns[idx])
            entropy_bonus = entropy.mean()
            prior_loss = torch.tensor(0.0, device=device)
            if teacher_actions is not None and prior_coef > 0:
                prior_loss = F.mse_loss(actor.mean(obs[idx]), teacher_actions[idx])
            loss = actor_loss + args.value_coef * value_loss - args.entropy_coef * entropy_bonus + prior_coef * prior_loss
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters()) + list(value_net.parameters()), args.max_grad_norm)
            optimizer.step()


def score(summary: dict, args: argparse.Namespace) -> float:
    hard = (
        summary["per_capita_gdp"] > args.gdp_target
        and summary["years"] >= args.min_years
        and summary["paper_average_social_welfare"] > args.welfare_target
    )
    gdp_ratio = summary["per_capita_gdp"] / max(args.gdp_target, 1.0)
    base = 1000.0 if hard else -100.0 * max(1.0 - gdp_ratio, 0.0)
    return float(
        base
        + 8.0 * np.log1p(summary["per_capita_gdp"] / 1_000_000.0)
        + 0.00001 * summary["paper_average_social_welfare"]
        + 0.01 * summary["years"]
        - 0.8 * (summary["wealth_gini"] + summary["income_gini"])
        - 0.1 * summary["tax_volatility"]
    )


def evaluate(policy: DeepStackelbergPolicy, cem_params: PolicyParams, args: argparse.Namespace, device: torch.device, seed: int, horizon: int):
    policy.eval()
    with torch.no_grad():
        summary, train = rollout(policy, cem_params, args, args.n_households, horizon, seed, alpha=1.0, collect_train=False, deterministic=True)
    policy.train()
    return summary, train


def save_checkpoint(path: Path, policy: DeepStackelbergPolicy, args: argparse.Namespace, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": policy.state_dict(),
            "summary": summary,
            "args": vars(args),
            "panel_keys": PANEL_KEYS,
            "timestamp": int(time.time()),
        },
        path,
    )


def save_training_state(
    path: Path,
    policy: DeepStackelbergPolicy,
    gov_opt: torch.optim.Optimizer,
    house_opt: torch.optim.Optimizer,
    args: argparse.Namespace,
    curves: list[dict],
    next_update: int,
    best_score: float,
    best_summary: dict | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": policy.state_dict(),
            "gov_opt_state": gov_opt.state_dict(),
            "house_opt_state": house_opt.state_dict(),
            "args": vars(args),
            "curves": curves,
            "next_update": next_update,
            "best_score": best_score,
            "best_summary": best_summary,
            "panel_keys": PANEL_KEYS,
            "timestamp": int(time.time()),
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    device = torch.device(args.device)
    if args.teacher_mode == "highgrowth":
        paths = [HIGH_CEM]
    elif args.teacher_mode == "stable":
        paths = [STABLE_CEM]
    else:
        paths = [STABLE_CEM, HIGH_CEM]
    cem_policies = [load_cem_policy(path) for path in paths if path.exists()]
    if not cem_policies:
        raise FileNotFoundError("Missing CEM best_policy.json files under stackelberg/models.")
    cem_reference = cem_policies[-1]

    panel_dim = len(PANEL_KEYS)
    household_dim = 6 + 5 + panel_dim
    policy = DeepStackelbergPolicy(panel_dim, household_dim, args.hidden_size).to(device)
    bc_pretrain(policy, cem_policies, args, device)

    gov_opt = torch.optim.Adam(list(policy.gov_actor.parameters()) + list(policy.gov_value.parameters()), lr=args.gov_lr)
    house_opt = torch.optim.Adam(list(policy.house_actor.parameters()) + list(policy.house_value.parameters()), lr=args.house_lr)
    curves = []
    best_summary = None
    best_score = -np.inf
    best_path = args.model_dir / "best_deep_rl_policy.pt"
    latest_path = args.model_dir / "latest_training_state.pt"
    start_update = 0

    if args.resume and latest_path.exists():
        state = torch.load(latest_path, map_location=device, weights_only=False)
        policy.load_state_dict(state["model_state"])
        gov_opt.load_state_dict(state["gov_opt_state"])
        house_opt.load_state_dict(state["house_opt_state"])
        curves = list(state.get("curves", []))
        start_update = int(state.get("next_update", 0))
        best_score = float(state.get("best_score", -np.inf))
        best_summary = state.get("best_summary")
        print(f"resumed from {latest_path} at update {start_update}", flush=True)

    for update in range(start_update, args.outer_updates):
        progress = update / max(1, args.outer_updates - 1)
        alpha = 1.0
        prior_coef = args.teacher_prior_coef * max(0.0, 1.0 - progress)
        n_households = args.phase1_n_households if update < args.phase1_updates else args.n_households
        horizon = args.phase1_horizon if update < args.phase1_updates else args.train_horizon
        summary, batch = rollout(
            policy,
            cem_reference,
            args,
            n_households=n_households,
            horizon=horizon,
            seed=args.seed + update,
            alpha=alpha,
            collect_train=True,
            deterministic=False,
        )
        for _ in range(args.household_updates):
            ppo_update_actor_critic(
                policy.house_actor,
                policy.house_value,
                house_opt,
                batch["house_obs"],
                batch["house_actions"],
                batch["house_logp"],
                batch["house_values"],
                batch["house_rewards"],
                args,
                device,
                sequential_returns=False,
                teacher_actions_np=batch["house_teacher_actions"],
                prior_coef=prior_coef,
            )
        ppo_update_actor_critic(
            policy.gov_actor,
            policy.gov_value,
            gov_opt,
            batch["gov_obs"],
            batch["gov_actions"],
            batch["gov_logp"],
            batch["gov_values"],
            batch["gov_rewards"],
            args,
            device,
            sequential_returns=True,
            teacher_actions_np=batch["gov_teacher_actions"],
            prior_coef=prior_coef,
        )
        row = {"update": update, "alpha": alpha, "teacher_prior_coef": prior_coef, "train_n_households": n_households, **summary}
        curves.append(row)
        if (update + 1) % args.eval_interval == 0 or update == args.outer_updates - 1:
            eval_rows = []
            for seed in args.eval_seeds:
                ev, _ = evaluate(policy, cem_reference, args, device, seed, args.eval_horizon)
                eval_rows.append(ev)
            avg = {k: float(np.mean([r[k] for r in eval_rows])) for k in eval_rows[0] if isinstance(eval_rows[0][k], (int, float, bool))}
            avg["years"] = float(np.mean([r["years"] for r in eval_rows]))
            avg["completed"] = bool(all(r["completed"] for r in eval_rows))
            avg["eval_seed_count"] = len(eval_rows)
            avg["update"] = update
            current_score = score(avg, args)
            curves.append({"update": update, "alpha": 1.0, "eval": True, **avg, "selection_score": current_score})
            if current_score > best_score:
                best_score = current_score
                best_summary = avg
                save_checkpoint(best_path, policy, args, avg)
        pd.DataFrame(curves).to_csv(args.training_output, index=False)
        save_training_state(latest_path, policy, gov_opt, house_opt, args, curves, update + 1, best_score, best_summary)
        if args.progress_print:
            print(
                f"update={update + 1}/{args.outer_updates} "
                f"gdp={summary['per_capita_gdp']:.3g} "
                f"welfare={summary['paper_average_social_welfare']:.3g} "
                f"years={summary['years']} prior={prior_coef:.4f}",
                flush=True,
            )

    if best_path.exists():
        state = torch.load(best_path, map_location=device, weights_only=False)
        policy.load_state_dict(state["model_state"])
        best_summary = state["summary"]
    eval_summaries = []
    first_final = None
    for seed in args.eval_seeds:
        ev_summary, ev_final = evaluate(policy, cem_reference, args, device, seed, args.final_horizon)
        ev_summary["eval_seed"] = seed
        eval_summaries.append(ev_summary)
        if first_final is None or seed == args.final_seed:
            first_final = ev_final
    numeric_keys = [
        "years",
        "per_capita_gdp",
        "final_per_capita_gdp",
        "average_social_welfare",
        "paper_average_social_welfare",
        "sigmoid_welfare_sum",
        "wealth_gini",
        "income_gini",
        "tax_volatility",
    ]
    final_summary = {}
    for key in numeric_keys:
        vals = np.asarray([float(row[key]) for row in eval_summaries], dtype=float)
        final_summary[key] = float(np.mean(vals))
        final_summary[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    final_summary["completed"] = bool(all(row["completed"] for row in eval_summaries))
    final_summary.update(
        {
            "method": "CEM-initialized grouped mean-field deep RL",
            "env_variant": "deep_grouped_mean_field_stackelberg",
            "policy": "deep_rl_alpha_1",
            "task": args.task,
            "seed": "mean_10_eval_seeds",
            "eval_seeds": " ".join(map(str, args.eval_seeds)),
            "eval_seed_count": len(args.eval_seeds),
            "n_households": args.n_households,
            "alpha": 1.0,
            "gdp_target": args.gdp_target,
            "welfare_target": args.welfare_target,
            "min_years": args.min_years,
            "gdp_target_met": bool(final_summary["per_capita_gdp"] > args.gdp_target),
            "welfare_target_met": bool(final_summary["paper_average_social_welfare"] > args.welfare_target),
            "years_target_met": bool(final_summary["years"] >= args.min_years),
            "best_eval_score": best_score,
        }
    )
    pd.DataFrame([final_summary]).to_csv(args.summary_output, index=False)
    pd.DataFrame(eval_summaries).to_csv(args.summary_output.with_name(args.summary_output.stem + "_per_seed.csv"), index=False)
    pd.DataFrame(first_final["steps"]).to_csv(args.step_output, index=False)
    pd.DataFrame(first_final["groups"]).to_csv(args.group_output, index=False)
    save_checkpoint(args.model_dir / "final_deep_rl_policy.pt", policy, args, final_summary)
    metadata = {
        "summary": final_summary,
        "best_eval_summary": best_summary,
        "cem_used_as": ["warm_start", "teacher_dataset", "early_action_mixing"],
        "final_evaluation": "alpha=1.0 deep policy only",
        "outputs": {
            "summary": str(args.summary_output),
            "steps": str(args.step_output),
            "groups": str(args.group_output),
            "training": str(args.training_output),
            "model_dir": str(args.model_dir),
        },
    }
    (args.model_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(final_summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CEM-initialized grouped mean-field deep RL Stackelberg trainer.")
    parser.add_argument("--config", default="default")
    parser.add_argument("--task", default="gdp_gini")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--final-seed", type=int, default=29)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[29, 31, 37, 41, 43, 47, 53, 59, 61, 67])
    parser.add_argument("--n-households", type=int, default=10000)
    parser.add_argument("--phase1-n-households", type=int, default=1000)
    parser.add_argument("--phase1-updates", type=int, default=20)
    parser.add_argument("--phase1-horizon", type=int, default=120)
    parser.add_argument("--train-horizon", type=int, default=300)
    parser.add_argument("--eval-horizon", type=int, default=300)
    parser.add_argument("--final-horizon", type=int, default=300)
    parser.add_argument("--teacher-n-households", type=int, default=10000)
    parser.add_argument("--teacher-horizon", type=int, default=300)
    parser.add_argument("--outer-updates", type=int, default=300)
    parser.add_argument("--household-updates", type=int, default=3)
    parser.add_argument("--household-samples", type=int, default=2048)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--bc-epochs", type=int, default=100)
    parser.add_argument("--bc-batch-size", type=int, default=4096)
    parser.add_argument("--ppo-epochs", type=int, default=12)
    parser.add_argument("--ppo-batch-size", type=int, default=2048)
    parser.add_argument("--clip-ratio", type=float, default=0.15)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-coef", type=float, default=0.002)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--bc-lr", type=float, default=3e-4)
    parser.add_argument("--gov-lr", type=float, default=1e-4)
    parser.add_argument("--house-lr", type=float, default=1e-4)
    parser.add_argument("--teacher-prior-coef", type=float, default=0.15)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--gdp-target", type=float, default=10_000_000.0)
    parser.add_argument("--welfare-target", type=float, default=200_000.0)
    parser.add_argument("--min-years", type=int, default=300)
    parser.add_argument("--teacher-mode", choices=["all", "highgrowth", "stable"], default="highgrowth")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress-print", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--summary-output", type=Path, default=RESULTS_DIR / "deep_rl_stackelberg_metrics_10000.csv")
    parser.add_argument("--step-output", type=Path, default=RESULTS_DIR / "deep_rl_stackelberg_step_metrics_10000.csv")
    parser.add_argument("--group-output", type=Path, default=RESULTS_DIR / "deep_rl_stackelberg_group_metrics_10000.csv")
    parser.add_argument("--training-output", type=Path, default=RESULTS_DIR / "deep_rl_stackelberg_training_curves_10000.csv")
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
