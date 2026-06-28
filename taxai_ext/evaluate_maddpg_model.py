from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import RESULTS_DIR, add_taxai_to_path, ensure_dirs, load_config, set_global_seed, taxai_cwd
from .evaluation import collect_rows, summarize_steps


add_taxai_to_path()
from agents.MADDPG_block.actor_critic import Actor  # noqa: E402


def _obs_wrap(global_obs: np.ndarray, private_obs: np.ndarray):
    global_obs = np.array(global_obs, dtype=np.float32, copy=True)
    private_obs = np.array(private_obs, dtype=np.float32, copy=True)
    global_obs[0] /= 1e7
    global_obs[1] /= 1e5
    global_obs[3] /= 1e5
    global_obs[4] /= 1e5
    private_obs[:, 1] /= 1e5
    return global_obs, private_obs


def _load_actor(path: Path) -> Actor:
    state = torch.load(path, map_location="cpu")
    input_dim = int(state["fc1.weight"].shape[1])
    hidden_size = int(state["fc1.weight"].shape[0])
    output_dim = int(state["action_out.weight"].shape[0])
    actor = Actor(input_dim, output_dim, hidden_size=hidden_size)
    actor.load_state_dict(state)
    actor.eval()
    return actor


def build_action_fn(model_dir: Path, config: str, n_households: int, task: str, seed: int, noise_rate: float, epsilon: float):
    load_config(config=config, n_households=n_households, task=task, seed=seed)

    actors = []
    for i in range(4):
        state_path = model_dir / f"agent_{i}.pt"
        actors.append(_load_actor(state_path))
    house_action_dim = int(actors[0].action_out.out_features)

    def action_fn(env, global_obs, private_obs, rng):
        wrapped_global, wrapped_private = _obs_wrap(global_obs, private_obs)
        with torch.no_grad():
            gov_tensor = torch.tensor(wrapped_global, dtype=torch.float32)
            if rng.uniform() < epsilon:
                gov_action = rng.uniform(-1, 1, size=actors[3].action_out.out_features)
            else:
                gov_action = actors[3](gov_tensor).detach().cpu().numpy()
                gov_action = np.clip(gov_action + noise_rate * rng.random(gov_action.shape), -1, 1)

            n = env.households.n_households
            n_global = np.repeat(wrapped_global.reshape(1, -1), n, axis=0)
            house_obs = np.concatenate([n_global, wrapped_private], axis=1)
            sorted_indices = np.argsort(house_obs[:, -1])[::-1]
            sorted_obs = torch.tensor(house_obs[sorted_indices], dtype=torch.float32)
            sorted_actions = np.zeros((n, house_action_dim), dtype=np.float32)
            ranges = [
                range(0, max(1, int(0.1 * n))),
                range(max(1, int(0.1 * n)), max(2, int(0.5 * n))),
                range(max(2, int(0.5 * n)), n),
            ]
            for i, indices in enumerate(ranges):
                idx = list(indices)
                if idx:
                    if rng.uniform() < epsilon:
                        sorted_actions[idx] = rng.uniform(-1, 1, size=(len(idx), house_action_dim))
                    else:
                        action = actors[i](sorted_obs[idx]).detach().cpu().numpy()
                        sorted_actions[idx] = np.clip(action + noise_rate * rng.random(action.shape), -1, 1)
            house_action = sorted_actions[np.argsort(sorted_indices)]
        return {env.government.name: gov_action.astype(np.float32), env.households.name: house_action.astype(np.float32)}

    return action_fn


def stabilize_action_fn(base_action_fn, min_saving_action: float, max_labor_action: float, min_tax_action: float, max_spending_action: float):
    def action_fn(env, global_obs, private_obs, rng):
        action = base_action_fn(env, global_obs, private_obs, rng)
        gov_action = np.asarray(action[env.government.name], dtype=np.float32).copy()
        house_action = np.asarray(action[env.households.name], dtype=np.float32).copy()
        gov_action[0] = max(gov_action[0], min_tax_action)
        gov_action[2] = max(gov_action[2], min_tax_action)
        gov_action[4] = min(gov_action[4], max_spending_action)
        house_action[:, 0] = np.maximum(house_action[:, 0], min_saving_action)
        house_action[:, 1] = np.minimum(house_action[:, 1], max_labor_action)
        return {env.government.name: gov_action, env.households.name: house_action}

    return action_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved TaxAI MADDPG model.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--config", default="fast")
    parser.add_argument("--task", default="gdp_gini")
    parser.add_argument("--env-variant", choices=["original", "enhanced_obs"], default="original")
    parser.add_argument("--method-name", default="MADDPG learned policy")
    parser.add_argument("--policy-name", default="maddpg_model")
    parser.add_argument("--n-households", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 5])
    parser.add_argument("--noise-rate", type=float, default=0.0)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--stabilize-actions", action="store_true")
    parser.add_argument("--min-saving-action", type=float, default=0.6)
    parser.add_argument("--max-labor-action", type=float, default=0.7)
    parser.add_argument("--min-tax-action", type=float, default=-0.2)
    parser.add_argument("--max-spending-action", type=float, default=-0.8)
    parser.add_argument("--step-output", type=Path, default=RESULTS_DIR / "maddpg_step_metrics.csv")
    parser.add_argument("--summary-output", type=Path, default=RESULTS_DIR / "maddpg_metrics.csv")
    parser.add_argument("--group-output", type=Path, default=None)
    args = parser.parse_args()

    ensure_dirs()
    all_steps = []
    all_groups = []
    for seed in args.seeds:
        set_global_seed(seed)
        action_fn = build_action_fn(args.model_dir, args.config, args.n_households, args.task, seed, args.noise_rate, args.epsilon)
        if args.stabilize_actions:
            action_fn = stabilize_action_fn(
                action_fn,
                args.min_saving_action,
                args.max_labor_action,
                args.min_tax_action,
                args.max_spending_action,
            )
        steps, groups = collect_rows(
            method=args.method_name,
            env_variant=args.env_variant,
            policy_name=args.policy_name,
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
    if args.group_output is not None:
        group_df.to_csv(args.group_output, index=False)
    summary_df.to_csv(args.summary_output, index=False)

    final_path = RESULTS_DIR / "final_metrics.csv"
    if final_path.exists():
        final_df = pd.read_csv(final_path)
        final_df = pd.concat([final_df, summary_df], ignore_index=True)
        final_df.to_csv(final_path, index=False)
    print(f"wrote {args.step_output}")
    if args.group_output is not None:
        print(f"wrote {args.group_output}")
    print(f"wrote {args.summary_output}")
    print(f"updated {final_path}")


if __name__ == "__main__":
    main()
