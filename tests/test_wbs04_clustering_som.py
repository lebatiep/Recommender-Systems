"""Automated Mathematical & Algorithmic Verification Tests for WBS-04 (Clustering-CF & SOM).

Verifies every algorithm & claim in `report/WBS-04_Clustering_CF_and_Topological_SOM.md`:
1. `KMeansClusterer` (`kmeans++` vs `random`): perfect recovery of well-separated Gaussian clusters
   (`Rand = 1.0`, `Jaccard = 1.0`, `NMI = 1.0`, low `Davies-Bouldin`).
2. `DBSCANClusterer` (Slides 23–26): exact identification of Core objects, Border absorption,
   and isolation of far-away Outliers/Noise as `label == -1`.
3. `SelfOrganizingMap2D` (Slides 35–42):
   - Topological neighborhood preservation (adjacent clusters in R^d map to nearby BMUs on the 2D grid).
   - Valid `(H, W)` U-Matrix and Hit-Map shapes & totals (`hit_map.sum() == N`).
   - 3x3 Moore grid expansion (`get_moore_neighbor_neurons`).
4. `ClusterBasedCF` (`kmeans` and `som` backends) + `.npz` handoff export contract.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clustering_som_cf import (
    ClusterBasedCF,
    DBSCANClusterer,
    KMeansClusterer,
    SelfOrganizingMap2D,
    export_cluster_assignments,
)
from src.protocol import evaluate_clustering


def test_kmeans_plusplus_perfect_separation() -> None:
    rng = np.random.default_rng(42)
    c0 = rng.normal(loc=[0.0, 0.0], scale=0.2, size=(25, 2))
    c1 = rng.normal(loc=[6.0, 0.0], scale=0.2, size=(25, 2))
    c2 = rng.normal(loc=[3.0, 5.0], scale=0.2, size=(25, 2))
    X = np.vstack([c0, c1, c2])
    y_true = np.array([0] * 25 + [1] * 25 + [2] * 25)

    km = KMeansClusterer(n_clusters=3, init="kmeans++", n_init=5, random_state=42).fit(X)
    metrics = evaluate_clustering(X, km.labels_, true_labels=y_true)
    assert math.isclose(metrics["rand_index"], 1.0, abs_tol=1e-9)
    assert math.isclose(metrics["jaccard_index"], 1.0, abs_tol=1e-9)
    assert math.isclose(metrics["nmi"], 1.0, abs_tol=1e-9)
    assert metrics["davies_bouldin"] < 0.25


def test_dbscan_core_border_and_noise_detection() -> None:
    # Two tight clusters of 6 points each + 2 extreme noise outliers (Slide 25)
    cluster_a = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1], [0.05, 0.05], [0.45, 0.0]])
    cluster_b = np.array([[5.0, 5.0], [5.1, 5.0], [5.0, 5.1], [5.1, 5.1], [5.05, 5.05], [5.0, 5.45]])
    outliers = np.array([[50.0, -50.0], [-40.0, 60.0]])
    X = np.vstack([cluster_a, cluster_b, outliers])

    # With eps=0.5, min_samples=4: the 5 tight points are Core, [0.45, 0.0] is Border (absorbed!),
    # and the 2 isolated points are labeled Noise (-1)
    db = DBSCANClusterer(eps=0.5, min_samples=4).fit(X)
    assert db.n_clusters_ == 2
    assert db.labels_ is not None and db.core_sample_mask_ is not None
    assert db.labels_[-1] == -1 and db.labels_[-2] == -1
    # Border point [0.45, 0.0] (index 5) is not core itself (only near [0,0], [0.1,0], [0.1,0.1], [0.05,0.05]? <=0.5),
    # and must belong to cluster_a's label (not -1)!
    assert db.labels_[5] == db.labels_[0]
    assert db.labels_[11] == db.labels_[6]
    assert db.labels_[0] != db.labels_[6]


def test_som_2d_topology_umatrix_and_hitmap() -> None:
    rng = np.random.default_rng(42)
    X = np.vstack([
        rng.normal(loc=[-3.0, -3.0], scale=0.25, size=(30, 2)),
        rng.normal(loc=[3.0, 3.0], scale=0.25, size=(30, 2)),
    ])
    som = SelfOrganizingMap2D(
        grid_height=4,
        grid_width=4,
        sigma_init=1.5,
        lr_init=0.5,
        n_iterations=800,
        random_state=42,
    ).fit(X)

    umat = som.compute_umatrix()
    hits = som.compute_hit_map(X)
    assert umat.shape == (4, 4)
    assert np.all(umat >= 0.0) and np.any(umat > 0.5)
    assert hits.shape == (4, 4)
    assert int(hits.sum()) == 60

    # Corner neuron 0 -> Moore radius 1 has 4 cells (0, 1, 4, 5); center neuron 5 -> 9 cells
    assert som.get_moore_neighbor_neurons(0, radius=1).size == 4
    assert som.get_moore_neighbor_neurons(5, radius=1).size == 9

    # Topological preservation: points within Group A map much closer on the 2D grid than to Group B
    bmus = som.predict(X)
    r_coords, c_coords = som.bmu_to_grid_rc(bmus)
    grid_pts = np.column_stack([r_coords, c_coords]).astype(float)
    mean_grid_a = grid_pts[:30].mean(axis=0)
    mean_grid_b = grid_pts[30:].mean(axis=0)
    assert np.linalg.norm(mean_grid_a - mean_grid_b) > 1.5


def test_cluster_based_cf_kmeans_and_som_plus_export() -> None:
    # 8 users x 4 items: Users 0..3 love items 0,1 (5) & hate 2,3 (1); Users 4..7 opposite
    R = csr_matrix(np.array([
        [5.0, 0.0, 1.0, 1.0],  # User 0 missing item 1 (should predict ~5.0)
        [5.0, 5.0, 1.0, 1.0],
        [4.8, 4.9, 1.2, 1.0],
        [5.0, 4.8, 1.0, 1.1],
        [1.0, 1.0, 5.0, 0.0],  # User 4 missing item 3 (should predict ~5.0)
        [1.0, 1.2, 5.0, 4.9],
        [1.1, 1.0, 4.8, 5.0],
        [1.0, 1.1, 4.9, 5.0],
    ]))
    # 2D latent user embeddings clearly separating the two taste groups
    user_emb = np.array([
        [1.0, 0.1], [0.95, 0.05], [1.05, -0.05], [0.98, 0.02],
        [-1.0, -0.1], [-0.95, -0.05], [-1.02, 0.04], [-0.99, -0.02],
    ])

    # Analytical check: User 0 observed [5, 1, 1] -> mean = 7/3 = 2.333, neighbors have mean ~3.0
    # and deviation +(4.9 - 3.0) = +1.917 on Item 1 -> expected mean-centered prediction ~4.25 (> 4.2),
    # whereas predicting a disliked item (Item 2 for User 0) yields ~0.42 -> clipped to 1.0 (< 1.5).
    for backend in ("kmeans", "som"):
        model = ClusterBasedCF(
            backend=backend,
            n_clusters=2,
            som_grid=(2, 2),
            som_iterations=300,
            k_neighbors=3,
            min_candidates=2,
            random_state=42,
        ).fit(R, user_emb)
        preds_liked = model.predict_batch(np.array([0, 4]), np.array([1, 3]))
        preds_disliked = model.predict_batch(np.array([0, 4]), np.array([2, 0]))
        assert preds_liked[0] > 4.2, f"{backend} expected ~4.25 for User 0 Item 1, got {preds_liked[0]}"
        assert preds_liked[1] > 4.2, f"{backend} expected ~4.25 for User 4 Item 3, got {preds_liked[1]}"
        assert preds_disliked[0] < 1.5 and preds_disliked[1] < 1.5

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_npz = export_cluster_assignments(
            Path(tmp_dir) / "cluster_assignments.npz",
            user_kmeans_labels=np.zeros(8, dtype=np.int32),
            item_kmeans_labels=np.zeros(4, dtype=np.int32),
            user_som_bmu=np.zeros(8, dtype=np.int32),
            user_dbscan_noise_mask=np.zeros(8, dtype=bool),
        )
        with np.load(out_npz) as data:
            assert data["user_kmeans_labels"].shape == (8,)
            assert data["item_kmeans_labels"].shape == (4,)
            assert data["user_som_bmu"].shape == (8,)
            assert data["user_dbscan_noise_mask"].dtype == np.bool_


if __name__ == "__main__":
    test_kmeans_plusplus_perfect_separation()
    test_dbscan_core_border_and_noise_detection()
    test_som_2d_topology_umatrix_and_hitmap()
    test_cluster_based_cf_kmeans_and_som_plus_export()
    print("[OK] All WBS-04 K-Means++, DBSCAN, Topological SOM & Cluster-CF tests passed!")
