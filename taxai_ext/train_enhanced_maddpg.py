from __future__ import annotations

import argparse
from pathlib import Path

from .common import ROOT, add_taxai_to_path, load_config, set_global_seed, taxai_cwd
from .env_extensions import EnhancedObservationSociety


add_taxai_to_path()
from agents.MADDPG_block.MAAC import maddpg_agent  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MADDPG on the enhanced-observation TaxAI environment.")
    parser.add_argument("--config", default="fast")
    parser.add_argument("--task", default="gdp_gini")
    parser.add_argument("--n-households", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--epoch-length", type=int, default=60)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "enhanced_maddpg" / "run1")
    args = parser.parse_args()

    set_global_seed(args.seed)
    cfg = load_config(args.config, args.n_households, args.task, args.seed)
    cfg.Trainer["n_epochs"] = args.epochs
    cfg.Trainer["epoch_length"] = args.epoch_length
    cfg.Trainer["cuda"] = False

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with taxai_cwd():
        env = EnhancedObservationSociety(cfg.Environment)
        trainer = maddpg_agent(env, cfg.Trainer)
        trainer.model_path = args.output_dir
        trainer.learn()
    (args.output_dir / "README.txt").write_text(
        "Enhanced-observation MADDPG quick-run model. Government observation appends "
        "wealth/income Gini and top/bottom distribution shares.\n",
        encoding="utf-8",
    )
    print(f"wrote model files under {args.output_dir}")


if __name__ == "__main__":
    main()
