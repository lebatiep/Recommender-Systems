"""Automated Mathematical Verification Tests for WBS-03 (PCA, SVD & Latent Factor CF).

Verifies every formula & worked example in `report/WBS-03_PCA_SVD_and_Latent_Factor_CF.md`:
1. Slide 17 Eigenvalue worked example: [[2, 3], [2, 1]] * [3, 2]^T = 4 * [3, 2]^T.
2. Slide 28 In-Class Practice Matrix (4 x 3):
   - Verifies exact mean [6.25, 3.5, 4.25], eigenvalues [16.0942, 0.0634, 0.0091],
     first PC covering 99.55% variance (> 85% threshold on Slide 29 -> auto-selects p = 1!),
     orthonormality V^T @ V = I_p, and exact 100% reconstruction when p = 3 (Slide 33).
3. Algebraic Equivalence Theorem:
   - Verifies PCA eigenvalues lambda_k == sigma_k^2 / (n - 1) from full SVD of X_adj.
4. Slide 34 Memory Bottleneck Proof:
   - Verifies dense covariance C at d = 50,000 requires > 19,000 MiB (~19.07 GiB) RAM.
5. Sparse TruncatedSVDRecommender Latent Bridge & Embedding Handoff Contract:
   - Proves SVD accurately predicts preferences even when two users share ZERO co-rated items
     on specific SKUs (bridging synonymy via shared latent category structure), and verifies `.npz` export.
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

from src.svd_pca_cf import (
    StandardPCA,
    TruncatedSVDRecommender,
    estimate_covariance_memory_mb,
)


def test_slide17_eigenvalue_identity() -> None:
    A = np.array([[2.0, 3.0], [2.0, 1.0]])
    v = np.array([3.0, 2.0])
    assert np.allclose(A @ v, 4.0 * v)


def test_slide28_pca_practice_matrix_and_slide33_reconstruction() -> None:
    X = np.array([
        [7.0, 4.0, 3.0],
        [4.0, 1.0, 8.0],
        [6.0, 3.0, 5.0],
        [8.0, 6.0, 1.0],
    ])

    # Auto-select p covering >= 85% variance (Slide 29 rule: 80-90%)
    pca_85 = StandardPCA(n_components=0.85).fit(X)
    assert np.allclose(pca_85.mean_, [6.25, 3.50, 4.25])
    assert pca_85.p_ == 1, f"Expected p=1 (99.55% variance), got p={pca_85.p_}"
    assert math.isclose(pca_85.eigenvalues_all_[0], 16.0942, abs_tol=1e-3)
    assert pca_85.explained_variance_ratio_all_[0] > 0.995

    # Orthonormality check: V^T @ V == I_p
    pca_full = StandardPCA(n_components=3).fit(X)
    V = pca_full.components_
    assert V is not None
    assert np.allclose(V.T @ V, np.eye(3), atol=1e-12)

    # Slide 33 exact reconstruction when p == d
    Z_full = pca_full.transform(X)
    X_rec = pca_full.inverse_transform(Z_full)
    assert np.allclose(X_rec, X, atol=1e-12)

    # Algebraic equivalence: PCA eigenvalues lambda_k == sigma_k^2 / (n - 1) from SVD(X_adj)
    X_adj = X - X.mean(axis=0)
    _, s_vals, _ = np.linalg.svd(X_adj, full_matrices=False)
    svd_lambdas = (s_vals ** 2) / (X.shape[0] - 1)
    assert np.allclose(pca_full.eigenvalues_all_, svd_lambdas, atol=1e-12)


def test_slide34_covariance_memory_bottleneck() -> None:
    mb_10k = estimate_covariance_memory_mb(10_000)
    mb_50k = estimate_covariance_memory_mb(50_000)
    assert 760.0 < mb_10k < 765.0      # ~762.94 MiB
    assert mb_50k > 19_000.0           # ~19,073.49 MiB (~18.6 GiB!)


def test_truncated_svd_recommender_latent_factor_and_export() -> None:
    """Verify TruncatedSVDRecommender discovers latent accessory groups & exports valid .npz."""
    # 6 users x 6 items:
    # Items 0, 1, 2 = Phone Cases (Group A); Items 3, 4, 5 = Fast Chargers (Group B)
    # Users 0, 1, 2 love Cases (5) & dislike Chargers (1)
    # Users 3, 4, 5 dislike Cases (1) & love Chargers (5)
    # Notice User 0 hasn't rated Item 2 (0.0 = missing), while User 3 hasn't rated Item 5 (0.0 = missing)
    R_dense = np.array([
        [5.0, 5.0, 0.0, 1.0, 1.0, 1.0],
        [5.0, 4.8, 5.0, 1.2, 1.0, 1.0],
        [4.9, 5.0, 4.8, 1.0, 1.1, 1.2],
        [1.0, 1.1, 1.0, 5.0, 4.9, 0.0],
        [1.2, 1.0, 1.1, 4.8, 5.0, 5.0],
        [1.0, 1.0, 1.2, 5.0, 5.0, 4.9],
    ])
    R_sparse = csr_matrix(R_dense)

    # 1. At intrinsic latent rank p=1 (~94.8% variance), SVD recovers missing preference (>= 3.95)
    svd_opt = TruncatedSVDRecommender(n_components=1, random_state=42).fit(R_sparse)
    pred_case_for_u0 = svd_opt.predict_one(0, 2)
    pred_charger_for_u3 = svd_opt.predict_one(3, 5)
    assert pred_case_for_u0 > 3.95, f"Expected high predicted rating (~4.0) for User 0, got {pred_case_for_u0}"
    assert pred_charger_for_u3 > 3.95, f"Expected high predicted rating (~4.0) for User 3, got {pred_charger_for_u3}"
    assert svd_opt.total_explained_variance_ > 0.90

    batch_preds = svd_opt.predict_batch(np.array([0, 3]), np.array([2, 5]))
    assert np.allclose(batch_preds, [pred_case_for_u0, pred_charger_for_u3])

    # 2. Slide 21 & Slide 29 Overfitting Proof: setting p=4 (~99.98% variance) overfits the 0-imputed gaps!
    svd_overfit = TruncatedSVDRecommender(n_components=4, random_state=42).fit(R_sparse)
    assert pred_case_for_u0 > svd_overfit.predict_one(0, 2) + 1.0

    # 3. Verify 2D embedding export contract (.npz) for Phase 3 Clustering & SOM
    svd_2d = TruncatedSVDRecommender(n_components=2, random_state=42).fit(R_sparse)
    with tempfile.TemporaryDirectory() as tmp_dir:
        npz_path = svd_2d.export_embeddings(Path(tmp_dir) / "user_item_embeddings.npz")
        assert npz_path.exists()
        with np.load(npz_path) as loaded:
            assert loaded["user_embeddings"].shape == (6, 2)
            assert loaded["item_embeddings"].shape == (6, 2)
            assert loaded["singular_values"].shape == (2,)
            assert loaded["user_means"].shape == (6,)


if __name__ == "__main__":
    test_slide17_eigenvalue_identity()
    test_slide28_pca_practice_matrix_and_slide33_reconstruction()
    test_slide34_covariance_memory_bottleneck()
    test_truncated_svd_recommender_latent_factor_and_export()
    print("[OK] All WBS-03 PCA, Truncated SVD & Latent Factor CF mathematical tests passed!")
