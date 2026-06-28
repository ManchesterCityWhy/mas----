from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .common import ROOT, add_taxai_to_path, load_config, set_global_seed, taxai_cwd
from .env_extensions import EnhancedObservationSociety


add_taxai_to_path()
from agents.MADDPG_block.MAAC import maddpg_agent  # noqa: E402
from env.env_core import economic_society  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a TaxAI MADDPG reproduction run.")
    parser.add_argument("--config", default="fast")
    parser.add_argument("--task", default="gdp")
    parser.add_argument("--env-variant", choices=["original", "enhanced_obs"], default="original")
    parser.add_argument("--n-households", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--epoch-length", type=int, default=100)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--update-freq", type=int, default=2)
    parser.add_argument("--initial-train", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "maddpg_taxai" / "run_n100_gdp")
    args = parser.parse_args()

    set_global_seed(args.seed)
    cfg = load_config(args.config, args.n_households, args.task, args.seed)
    cfg.Trainer["n_epochs"] = args.epochs
    cfg.Trainer["epoch_length"] = args.epoch_length
    cfg.Trainer["hidden_size"] = args.hidden_size
    cfg.Trainer["batch_size"] = args.batch_size
    cfg.Trainer["update_freq"] = args.update_freq
    cfg.Trainer["initial_train"] = args.initial_train
    cfg.Trainer["eval_episodes"] = args.eval_episodes
    cfg.Trainer["save_interval"] = args.save_interval
    cfg.Trainer["cuda"] = False

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env_cls = EnhancedObservationSociety if args.env_variant == "enhanced_obs" else economic_society
    with taxai_cwd():
        env = env_cls(cfg.Environment)
        trainer = maddpg_agent(env, cfg.Trainer)
        trainer.model_path = args.output_dir
        trainer.learn()
        for agent_i, agent in enumerate(trainer.agents):
            torch.save(agent.actor_network.state_dict(), args.output_dir / f"agent_{agent_i}.pt")

    (args.output_dir / "README.txt").write_text(
        "\n".join(
            [
                "TaxAI MADDPG reproduction run.",
                f"env_variant={args.env_variant}",
                f"task={args.task}",
                f"n_households={args.n_households}",
                f"steps={args.epochs * args.epoch_length}",
                "This entry point keeps original TaxAI and enhanced-observation MADDPG runs separate.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote model files under {args.output_dir}")


if __name__ == "__main__":
    main()
