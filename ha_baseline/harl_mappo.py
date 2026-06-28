from __future__ import annotations

import sys

from . import harl_haa2c as base


base.ALGO = "mappo"
base.METHOD_NAME = "HARL-MAPPO reproduction"
base.POLICY_NAME = "harl_mappo_model"
base.MODEL_ROOT = base.ROOT / "models" / "harl_mappo_taxai"
base.RUN_DIR = base.MODEL_ROOT / "run_quick"
base.HARL_LOG_ROOT = base.MODEL_ROOT / "harl_runs"


def main() -> None:
    sys.argv[0] = "python -m ha_baseline.harl_mappo"
    base.main()


if __name__ == "__main__":
    main()
