from __future__ import annotations

import contextlib
import os
import random
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TAXAI_ROOT = ROOT / "external" / "TaxAI"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"


def add_taxai_to_path() -> None:
    taxai = str(TAXAI_ROOT)
    if taxai not in sys.path:
        sys.path.insert(0, taxai)


@contextlib.contextmanager
def taxai_cwd():
    old = Path.cwd()
    os.chdir(TAXAI_ROOT)
    try:
        yield
    finally:
        os.chdir(old)


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_config(config: str = "fast", n_households: int = 10, task: str = "gdp_gini", seed: int = 2):
    add_taxai_to_path()
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(TAXAI_ROOT / "cfg" / f"{config}.yaml")
    cfg.seed = seed
    cfg.Trainer["n_households"] = n_households
    cfg.Environment.Entities[1]["entity_args"].n = n_households
    cfg.Environment.env_core["env_args"].gov_task = task
    cfg.Trainer["cuda"] = False
    return cfg


def write_environment_snapshot(path: Path) -> None:
    add_taxai_to_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append(f"workspace={ROOT}")
    lines.append(f"taxai_root={TAXAI_ROOT}")
    lines.append(f"python={sys.executable}")
    for name in ["numpy", "torch", "gym", "pygame", "pandas", "matplotlib", "omegaconf"]:
        try:
            mod = __import__(name)
            lines.append(f"{name}={getattr(mod, '__version__', 'unknown')}")
        except Exception as exc:
            lines.append(f"{name}=missing ({exc})")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

