from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import shutil
import sys
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from gym.spaces import Box
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
TAXAI_ROOT = ROOT / "external" / "TaxAI"
HARL_ROOT = ROOT / "external" / "HARL"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"
MODEL_ROOT = ROOT / "models" / "harl_haa2c_taxai"
RUN_DIR = MODEL_ROOT / "run_quick"
HARL_LOG_ROOT = MODEL_ROOT / "harl_runs"

for path in [str(HARL_ROOT), str(TAXAI_ROOT)]:
    if path not in sys.path:
        sys.path.insert(0, path)

if "setproctitle" not in sys.modules:
    fallback = types.ModuleType("setproctitle")
    fallback.setproctitle = lambda _title: None
    sys.modules["setproctitle"] = fallback

if "quantecon" not in sys.modules:
    quantecon_stub = types.ModuleType("quantecon")
    quantecon_stub.lorenz_curve = lambda wealths: (
        np.linspace(0.0, 1.0, len(wealths) + 1),
        np.linspace(0.0, 1.0, len(wealths) + 1),
    )
    sys.modules["quantecon"] = quantecon_stub

from env.env_core import economic_society  # noqa: E402
from harl.algorithms.actors import ALGO_REGISTRY  # noqa: E402
from harl.common.base_logger import BaseLogger  # noqa: E402
from harl.envs.env_wrappers import ShareDummyVecEnv  # noqa: E402
from harl.utils import configs_tools  # noqa: E402
from harl.utils import envs_tools  # noqa: E402
from harl.utils.configs_tools import get_defaults_yaml_args  # noqa: E402
from harl.utils.trans_tools import _t2n  # noqa: E402


@contextlib.contextmanager
def taxai_cwd():
    old = Path.cwd()
    os.chdir(TAXAI_ROOT)
    try:
        yield
    finally:
        os.chdir(old)


class TaxAILogger(BaseLogger):
    def get_task_name(self):
        return self.env_args.get("task", "gdp_gini")


class TaxAIEnv:
    """Expose TaxAI as a HARL environment without editing HARL source."""

    def __init__(self, args):
        self.args = dict(args)
        self.n_households = int(self.args.get("n_households", 10))
        self.task = self.args.get("task", "gdp_gini")
        self.episode_length = int(self.args.get("episode_length", 100))
        self.seed_value = int(self.args.get("seed", 2))
        self.n_agents = self.n_households + 1
        self.obs_dim = 9
        self.share_obs_dim = 7 + 2 * self.n_households
        self.action_dim = 5
        self.observation_space = [
            Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]
        self.share_observation_space = [
            Box(low=-np.inf, high=np.inf, shape=(self.share_obs_dim,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]
        self.action_space = [
            Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]
        self.env = self._make_env()

    def _make_env(self):
        cfg = OmegaConf.load(TAXAI_ROOT / "cfg" / f"{self.args.get('taxai_config', 'default')}.yaml")
        cfg.Environment.Entities[1]["entity_args"].n = self.n_households
        cfg.Environment.env_core["env_args"].gov_task = self.task
        with taxai_cwd():
            env = economic_society(cfg.Environment)
        env.episode_length = self.episode_length
        return env

    def seed(self, seed):
        self.seed_value = int(seed)
        random.seed(self.seed_value)
        np.random.seed(self.seed_value)

    def _agent_obs(self, global_obs, private_obs):
        global_obs = np.asarray(global_obs, dtype=np.float32).reshape(-1)
        private_obs = np.asarray(private_obs, dtype=np.float32)
        obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        obs[0, : global_obs.shape[0]] = global_obs
        for i in range(self.n_households):
            obs[i + 1] = np.concatenate([global_obs, private_obs[i].astype(np.float32)])
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def _share_obs(self, global_obs, private_obs):
        state = np.concatenate(
            [
                np.asarray(global_obs, dtype=np.float32).reshape(-1),
                np.asarray(private_obs, dtype=np.float32).reshape(-1),
            ]
        )
        state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        return np.repeat(state.reshape(1, -1), self.n_agents, axis=0).astype(np.float32)

    def _format_obs(self, global_obs, private_obs):
        return self._agent_obs(global_obs, private_obs), self._share_obs(global_obs, private_obs)

    def _info(self):
        base = {
            "step": int(self.env.step_cnt),
            "per_capita_gdp": float(getattr(self.env, "per_household_gdp", 0.0)),
            "wealth_gini": float(getattr(self.env, "wealth_gini", 0.0)),
            "income_gini": float(getattr(self.env, "income_gini", 0.0)),
            "government_reward": float(getattr(self.env, "government_reward", 0.0)),
            "mean_household_utility": float(
                np.mean(getattr(self.env, "households_reward", np.zeros((self.n_households, 1))))
            ),
        }
        return [dict(base) for _ in range(self.n_agents)]

    def reset(self):
        with taxai_cwd():
            global_obs, private_obs = self.env.reset()
        obs, share_obs = self._format_obs(global_obs, private_obs)
        return obs, share_obs, None

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        gov_action = np.clip(actions[0, :5], -1.0, 1.0)
        house_action = np.clip(actions[1 : self.n_agents, :2], -1.0, 1.0)
        action_dict = {
            self.env.government.name: gov_action,
            self.env.households.name: house_action,
        }
        with taxai_cwd():
            global_obs, private_obs, gov_reward, house_reward, done = self.env.step(action_dict)
        done = bool(done or self.env.step_cnt >= self.episode_length)
        obs, share_obs = self._format_obs(global_obs, private_obs)
        rewards = np.zeros((self.n_agents, 1), dtype=np.float32)
        rewards[0, 0] = float(gov_reward)
        rewards[1:, 0] = np.asarray(house_reward, dtype=np.float32).reshape(-1)
        dones = np.full((self.n_agents,), done, dtype=bool)
        return obs, share_obs, rewards, dones, self._info(), None

    def close(self):
        self.env.close()


def _patch_harl_runtime():
    import harl.envs as harl_envs

    def make_taxai_env(_env_name, seed, n_threads, env_args):
        def init_env():
            env = TaxAIEnv(env_args)
            env.seed(seed)
            return env

        return ShareDummyVecEnv([init_env for _ in range(n_threads)])

    def make_train_env(env_name, seed, n_threads, env_args):
        if env_name == "taxai":
            return make_taxai_env(env_name, seed, n_threads, env_args)
        return envs_tools.make_train_env(env_name, seed, n_threads, env_args)

    def make_eval_env(env_name, seed, n_threads, env_args):
        if env_name == "taxai":
            return make_taxai_env(env_name, seed * 50000, n_threads, env_args)
        return envs_tools.make_eval_env(env_name, seed, n_threads, env_args)

    def make_render_env(env_name, seed, env_args):
        if env_name == "taxai":
            env = TaxAIEnv(env_args)
            env.seed(seed * 60000)
            return env, True, True, True, 1
        return envs_tools.make_render_env(env_name, seed, env_args)

    def get_num_agents(env, env_args, envs):
        if env == "taxai":
            return envs.n_agents
        return envs_tools.get_num_agents(env, env_args, envs)

    original_get_task_name = configs_tools.get_task_name

    def get_task_name(env, env_args):
        if env == "taxai":
            return env_args.get("task", "gdp_gini")
        return original_get_task_name(env, env_args)

    envs_tools.make_train_env = make_train_env
    envs_tools.make_eval_env = make_eval_env
    envs_tools.make_render_env = make_render_env
    envs_tools.get_num_agents = get_num_agents
    configs_tools.get_task_name = get_task_name
    harl_envs.LOGGER_REGISTRY["taxai"] = TaxAILogger


_patch_harl_runtime()
from harl.runners import RUNNER_REGISTRY  # noqa: E402


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _base_configs(args):
    algo_args, env_args = get_defaults_yaml_args("haa2c", "gym")
    env_args.clear()
    env_args.update(
        {
            "task": args.task,
            "n_households": args.n_households,
            "episode_length": args.episode_length,
            "taxai_config": "default",
            "seed": args.seed,
            "state_type": "EP",
        }
    )
    algo_args["seed"]["seed_specify"] = True
    algo_args["seed"]["seed"] = args.seed
    algo_args["device"]["cuda"] = False
    algo_args["device"]["torch_threads"] = 1
    algo_args["train"]["n_rollout_threads"] = 1
    algo_args["train"]["num_env_steps"] = args.num_env_steps
    algo_args["train"]["episode_length"] = args.episode_length
    algo_args["train"]["log_interval"] = 1
    algo_args["train"]["eval_interval"] = max(1, args.eval_interval)
    algo_args["train"]["use_linear_lr_decay"] = False
    algo_args["eval"]["use_eval"] = True
    algo_args["eval"]["n_eval_rollout_threads"] = 1
    algo_args["eval"]["eval_episodes"] = 1
    algo_args["model"]["hidden_sizes"] = [args.hidden_size, args.hidden_size]
    algo_args["algo"]["a2c_epoch"] = args.a2c_epoch
    algo_args["algo"]["critic_epoch"] = args.critic_epoch
    algo_args["algo"]["actor_num_mini_batch"] = 1
    algo_args["algo"]["critic_num_mini_batch"] = 1
    algo_args["logger"]["log_dir"] = str(HARL_LOG_ROOT)
    return algo_args, env_args


def shape_check(args):
    set_global_seed(args.seed)
    env = TaxAIEnv(vars(args))
    env.seed(args.seed)
    obs, share_obs, available_actions = env.reset()
    actions = np.zeros((env.n_agents, env.action_dim), dtype=np.float32)
    next_obs, next_share_obs, rewards, dones, infos, _ = env.step(actions)
    print(f"n_agents={env.n_agents}")
    print(f"obs_shape={obs.shape}, share_obs_shape={share_obs.shape}, available_actions={available_actions}")
    print(f"next_obs_shape={next_obs.shape}, next_share_obs_shape={next_share_obs.shape}")
    print(f"rewards_shape={rewards.shape}, dones_shape={dones.shape}, first_info={infos[0]}")
    env.close()


def _write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _copy_checkpoint(run_dir: Path, save_dir: Path, config: dict):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    for path in save_dir.glob("*.pt"):
        shutil.copy2(path, RUN_DIR / path.name)
    _write_json(RUN_DIR / "model_config.json", config)
    _write_json(
        RUN_DIR / "run_info.json",
        {"source_run_dir": str(run_dir), "source_model_dir": str(save_dir)},
    )


def train(args):
    ensure_dirs()
    set_global_seed(args.seed)
    algo_args, env_args = _base_configs(args)
    main_args = {"algo": "haa2c", "env": "taxai", "exp_name": "run_quick"}
    runner = RUNNER_REGISTRY["haa2c"](main_args, algo_args, env_args)
    try:
        runner.run()
        runner.save()
        run_dir = Path(runner.run_dir)
        save_dir = Path(runner.save_dir)
    finally:
        runner.close()
    config = {"main_args": main_args, "algo_args": algo_args, "env_args": env_args}
    _copy_checkpoint(run_dir, save_dir, config)
    progress = run_dir / "progress.txt"
    rows = []
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if len(parts) >= 2:
                rows.append(
                    {
                        "algorithm": "harl_haa2c",
                        "task": args.task,
                        "steps": float(parts[0]),
                        "eval_average_episode_reward": float(parts[1]),
                    }
                )
    if rows:
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "harl_haa2c_training_curves.csv", index=False)
    print(f"wrote checkpoint files under {RUN_DIR}")


def _load_actors(model_dir: Path, env: TaxAIEnv, config: dict):
    algo_args = config["algo_args"]
    actor_args = {**algo_args["model"], **algo_args["algo"]}
    actors = []
    for agent_id in range(env.n_agents):
        actor = ALGO_REGISTRY["haa2c"](
            actor_args,
            env.observation_space[agent_id],
            env.action_space[agent_id],
            device=torch.device("cpu"),
        )
        state = torch.load(model_dir / f"actor_agent{agent_id}.pt", map_location="cpu")
        actor.actor.load_state_dict(state)
        actor.prep_rollout()
        actors.append(actor)
    return actors, algo_args


def _episode_metrics(env: TaxAIEnv, actors, algo_args: dict):
    obs, _, _ = env.reset()
    recurrent_n = algo_args["model"]["recurrent_n"]
    hidden_size = algo_args["model"]["hidden_sizes"][-1]
    rnn_states = [
        np.zeros((1, recurrent_n, hidden_size), dtype=np.float32)
        for _ in range(env.n_agents)
    ]
    masks = [np.ones((1, 1), dtype=np.float32) for _ in range(env.n_agents)]
    rows = []
    done = False
    step = 0
    while not done and step < env.episode_length:
        action_rows = []
        for agent_id, actor in enumerate(actors):
            action, next_rnn = actor.act(
                obs[agent_id].reshape(1, -1),
                rnn_states[agent_id],
                masks[agent_id],
                None,
                deterministic=True,
            )
            rnn_states[agent_id] = _t2n(next_rnn)
            action_rows.append(_t2n(action).reshape(-1))
        obs, _, rewards, dones, infos, _ = env.step(np.asarray(action_rows, dtype=np.float32))
        step += 1
        done = bool(np.all(dones))
        info = infos[0]
        rows.append(
            {
                "gov_reward": float(rewards[0, 0]),
                "mean_household_utility": float(np.mean(rewards[1:, 0])),
                "per_capita_gdp": info["per_capita_gdp"],
                "wealth_gini": info["wealth_gini"],
                "income_gini": info["income_gini"],
            }
        )
    df = pd.DataFrame(rows)
    return {
        "method": "HARL-HAA2C quick",
        "env_variant": "harl_taxai",
        "policy": "harl_haa2c_model",
        "task": env.task,
        "seed": env.seed_value,
        "years": float(step),
        "gov_reward": float(df["gov_reward"].sum()) if not df.empty else 0.0,
        "average_social_welfare": float(df["mean_household_utility"].sum()) if not df.empty else 0.0,
        "per_capita_gdp": float(df["per_capita_gdp"].mean()) if not df.empty else 0.0,
        "wealth_gini": float(df["wealth_gini"].mean()) if not df.empty else 0.0,
        "income_gini": float(df["income_gini"].mean()) if not df.empty else 0.0,
    }


def evaluate(args):
    ensure_dirs()
    config = json.loads((args.model_dir / "model_config.json").read_text(encoding="utf-8"))
    env_args = dict(config["env_args"])
    env_args["episode_length"] = args.episode_length
    env_args["seed"] = args.seed
    env = TaxAIEnv(env_args)
    env.seed(args.seed)
    actors, algo_args = _load_actors(args.model_dir, env, config)
    rows = []
    for episode in range(args.episodes):
        env.seed(args.seed + episode)
        metric = _episode_metrics(env, actors, algo_args)
        metric["episode"] = episode
        rows.append(metric)
    env.close()
    episode_df = pd.DataFrame(rows)
    summary = (
        episode_df.groupby(["method", "env_variant", "policy", "task"], as_index=False)
        .agg(
            years=("years", "mean"),
            gov_reward=("gov_reward", "mean"),
            average_social_welfare=("average_social_welfare", "mean"),
            per_capita_gdp=("per_capita_gdp", "mean"),
            wealth_gini=("wealth_gini", "mean"),
            income_gini=("income_gini", "mean"),
        )
    )
    summary["seed"] = str(args.seed)
    summary["episode"] = f"mean_{args.episodes}"
    summary["step"] = summary["years"]
    summary["GDP"] = summary["per_capita_gdp"]
    summary["welfare"] = summary["average_social_welfare"]
    summary["Gini"] = summary["wealth_gini"]
    summary.to_csv(RESULTS_DIR / "harl_haa2c_metrics.csv", index=False)
    final_path = RESULTS_DIR / "final_metrics.csv"
    if final_path.exists():
        final_df = pd.read_csv(final_path)
        final_df = final_df[final_df["policy"] != "harl_haa2c_model"]
        pd.concat([final_df, summary], ignore_index=True, sort=False).to_csv(final_path, index=False)
    print(f"wrote {RESULTS_DIR / 'harl_haa2c_metrics.csv'}")


def summarize(_args):
    ensure_dirs()
    curve_path = RESULTS_DIR / "harl_haa2c_training_curves.csv"
    if curve_path.exists():
        curve = pd.read_csv(curve_path)
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.plot(curve["steps"], curve["eval_average_episode_reward"], marker="o")
        ax.set_title("HARL-HAA2C quick evaluation reward")
        ax.set_xlabel("Training steps")
        ax.set_ylabel("Eval average episode reward")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        out = FIGURES_DIR / "harl_haa2c_training_curves.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"wrote {out}")


def build_parser():
    parser = argparse.ArgumentParser(description="Quick HARL-HAA2C reproduction for TaxAI.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["shape-check", "train", "evaluate", "summarize"]:
        p = sub.add_parser(name)
        p.add_argument("--task", default="gdp_gini")
        p.add_argument("--n-households", type=int, default=10)
        p.add_argument("--episode-length", type=int, default=300)
        p.add_argument("--seed", type=int, default=2)
        p.add_argument("--hidden-size", type=int, default=128)
        p.add_argument("--num-env-steps", type=int, default=20000)
        p.add_argument("--eval-interval", type=int, default=10)
        p.add_argument("--a2c-epoch", type=int, default=2)
        p.add_argument("--critic-epoch", type=int, default=2)
        p.add_argument("--episodes", type=int, default=2)
        p.add_argument("--model-dir", type=Path, default=RUN_DIR)
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "shape-check":
        shape_check(args)
    elif args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "summarize":
        summarize(args)


if __name__ == "__main__":
    main()
