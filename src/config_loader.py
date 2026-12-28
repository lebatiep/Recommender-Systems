"""Configuration loader and global seed lock for reproducible ML2 experiments."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def get_project_root() -> Path:
    """Return the absolute path to the repository root directory."""
    return Path(__file__).resolve().parent.parent


def set_global_seed(seed: int = 42) -> None:
    """Lock Python, OS hash, and NumPy PRNG seeds for 100% reproducible splits & runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml and automatically lock the global random seed."""
    root = get_project_root()
    target = Path(config_path) if config_path is not None else (root / "config.yaml")
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")

    with target.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    seed = int(cfg.get("project", {}).get("random_state", 42))
    set_global_seed(seed)
    return cfg
