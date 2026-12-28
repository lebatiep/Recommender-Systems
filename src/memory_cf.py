"""Module 1B: Memory-Based Collaborative Filtering Baseline (User-KNN & Item-KNN).

Owner: Trung Dũng (WBS-11)
Slide Reference:
  - Chapter 2: Data Preparation & Analysis (Slide 20: Cosine Similarity & Distance Measures)
  - Classification I (Slides 17–19: k-NN Pros & Cons)
  - Survey Paper: Su & Khoshgoftaar (2009), Section 2 (Memory-Based CF: Cosine vs. Pearson)
"""

from __future__ import annotations

from typing import Any

from .config_loader import load_config


def run_memory_cf_experiments(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for User-based & Item-based KNN-CF baseline experiments."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"TODO (Trung Dũng - WBS-11): Evaluate neighbors k={config['memory_cf']['neighbors_k']}."
    )
