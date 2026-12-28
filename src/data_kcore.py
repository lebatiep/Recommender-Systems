"""Module 1A: Raw Data Cleaning, Iterative K-Core Filtering & Side-Feature Scaling.

Owner: Trung Dũng (WBS-06, WBS-07, WBS-08, WBS-09)
Slide Reference:
  - Chapter 2: Data Preparation & Analysis (Slides 11–19, Amazon K-core on Slide 15)
  - Data Mining: Statistics & Dimensionality Reduction (Slides 8–16: Mean, Var, Cov, Corr)

Expected Outputs (Handoff Contract):
  1. `data/processed/amazon_{5,10,15}core.parquet` with columns:
     `user_idx` (int32, 0..N-1), `item_idx` (int32, 0..M-1),
     `user_id` (str), `item_id` (str), `rating` (float32), `timestamp` (int64), `category` (str).
  2. `data/processed/side_features_scaled.npz` containing:
     `X_minmax` (float32, [M, d]), `X_zscore` (float32, [M, d]),
     `feature_names` (str array, [d]), `category_labels` (int32, [M]).
"""

from __future__ import annotations

from typing import Any

from .config_loader import load_config


def run_kcore_pipeline(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for Trung Dũng's K-Core cleaning & feature scaling pipeline."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"TODO (Trung Dũng - WBS-07..09): Implement K-core levels {config['kcore']['levels']}."
    )
