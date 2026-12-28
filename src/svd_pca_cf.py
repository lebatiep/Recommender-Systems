"""Module 2: Dimensionality Reduction (PCA vs. Truncated SVD) & Latent Factor CF.

Owner: Minh Hoàng (WBS-12, WBS-13, WBS-14, WBS-15, WBS-16)
Slide Reference:
  - Data Mining: Statistics & Dimensionality Reduction (Slides 17–38)
    * Slide 27: 5-step PCA algorithm
    * Slide 29: Choosing p to cover 80–90% explained variance
    * Slide 34: d x d covariance matrix bottleneck when d ~ 10^4
    * Slides 35–38: Singular Value Decomposition X = U * Sigma * V^T

Expected Output (Handoff Contract):
  `data/embeddings/user_item_embeddings.npz` containing:
    `user_embeddings` (float32, [N, p_opt]),
    `item_embeddings` (float32, [M, p_opt]),
    `singular_values` (float32, [p_opt]),
    `user_means` (float32, [N]).
"""

from __future__ import annotations

from typing import Any

from .config_loader import load_config


def run_svd_pca_pipeline(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for Minh Hoàng's PCA vs. Truncated SVD & Latent Factor CF experiments."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"TODO (Minh Hoàng - WBS-12..16): Sweep SVD components {config['dimensionality_reduction']['svd_components_grid']}."
    )
