"""Module 3B: 2-Way Bi-Clustering (Spectral Co-Clustering & Co-Clustering CF).

Owner: Tiệp (Team Leader — WBS-22, WBS-23, WBS-24, WBS-25)
Slide & Paper Reference:
  - LIST OF PROJECTS: Project #4 Recommender Systems (p. 2: mandatory bi-clustering study)
  - Data Mining: Clustering (Slide 8: Amazon Cell Phones & Accessories; Slide 9: Visualization)
  - Survey Paper: Su & Khoshgoftaar (2009) [Co-Clustering CF, George & Merugu]
  - Survey Paper: Chen et al., IEEE Access #8506344 (2018) [Data Sparsity mitigation]

Expected Output (Handoff Contract):
  `data/embeddings/bicluster_features.npz` containing:
    `user_bicluster_id` (int32, [N]),
    `item_bicluster_id` (int32, [M]),
    `cocli_block_means` (float32, [k, l]),
    `user_biases` (float32, [N]),
    `item_biases` (float32, [M]).
"""

from __future__ import annotations

from typing import Any

from .config_loader import load_config


def run_biclustering_pipeline(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for Leader Tiệp's Spectral Bi-Clustering & Co-Clustering CF experiments."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"TODO (Tiệp - WBS-22..25): Sweep user/item clusters {config['biclustering']['user_clusters_grid']}."
    )
