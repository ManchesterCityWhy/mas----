from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RESULTS_DIR, ROOT, ensure_dirs


def read_curve(run_dir: Path, models_root: Path) -> pd.DataFrame:
    steps = np.loadtxt(run_dir / "steps.txt", ndmin=1)
    gov = np.loadtxt(run_dir / "gov_reward.txt", ndmin=1)
    house = np.loadtxt(run_dir / "house_reward.txt", ndmin=1)
    n = min(len(steps), len(gov), len(house))
    rel = run_dir.relative_to(models_root)
    alg = rel.parts[0]
    n_households = rel.parts[1] if len(rel.parts) >= 3 else "10"
    return pd.DataFrame(
        {
            "algorithm": alg,
            "n_households": n_households,
            "run": run_dir.name,
            "steps": steps[:n],
            "gov_reward": gov[:n],
            "average_social_welfare": house[:n],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect TaxAI training curves into one CSV.")
    parser.add_argument("--models-root", type=Path, action="append")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "training_curves.csv")
    args = parser.parse_args()

    ensure_dirs()
    roots = args.models_root or [
        ROOT / "external" / "TaxAI" / "agents" / "models",
        ROOT / "models",
    ]
    frames = []
    for models_root in roots:
        if not models_root.exists():
            continue
        run_dirs = list(models_root.glob("*/*/run*")) + list(models_root.glob("*/run*"))
        for run_dir in sorted(set(run_dirs)):
            if (run_dir / "steps.txt").exists() and (run_dir / "gov_reward.txt").exists() and (run_dir / "house_reward.txt").exists():
                frames.append(read_curve(run_dir, models_root))
    if not frames:
        raise SystemExit(f"No training curves found under {roots}")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
