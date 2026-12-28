"""Shared Split Loader & Sparse Matrix Builder (WBS-01 & WBS-10 — Leader Tiệp & Trung Dũng).

Ensures all 5 teammates load the EXACT same 80/20 Train/Test split and Cold-Start evaluation subset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from .config_loader import get_project_root, load_config


def build_sparse_interaction_matrix(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_items: int,
) -> csr_matrix:
    """Construct a CSR sparse User x Item rating matrix R of shape (n_users, n_items)."""
    return csr_matrix(
        (np.asarray(ratings, dtype=np.float32), (user_idx, item_idx)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )


def get_split_paths(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    """Return canonical paths for train, standard test, and cold-start test splits."""
    config = cfg or load_config()
    root = get_project_root()
    p = config["paths"]
    return {
        "train": root / p["train_ratings_file"],
        "test": root / p["test_ratings_file"],
        "cold_start_test": root / p["cold_start_test_file"],
    }
