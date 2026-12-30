"""Module 2: Dimensionality Reduction (PCA vs. Truncated SVD) & Latent Factor CF (WBS-03 & WBS-12..16).

Owners:
  - WBS-03 (Mathematical Foundations, Exact Slide 27 PCA & Slide 35 Sparse SVD Core): Minh Hoàng (Reviewed by Leader Tiệp)
  - WBS-12..16 (Amazon K-Core Variance Sweep, 2D/3D Visualization & Embedding Export): Minh Hoàng

Slide & Literature References:
  - Data Mining: Statistics & Dimensionality Reduction (Dr. Nhat-Quang Doan)
    * Slides 17–20: Eigenvalues & orthonormal eigenvectors
    * Slide 27: 5-step Principal Components Analysis (PCA) algorithm
    * Slide 29: Choosing p to cover 80–90% explained variance
    * Slide 33: Data compression & reconstruction X_comp = X_adj @ V @ V^T + X_bar
    * Slide 34: Covariance matrix C (d x d) memory bottleneck when d ~ 10^4
    * Slides 35–38: Singular Value Decomposition X = U * Sigma * V^T
  - Survey Paper: Su & Khoshgoftaar (2009), Section 3; Sarwar et al. (2000)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from .config_loader import load_config
from .memory_cf import compute_sparse_row_means


def estimate_covariance_memory_mb(d: int, dtype_bytes: int = 8) -> float:
    """Return exact RAM (in MiB) required just to allocate a dense d x d covariance matrix C (Slide 34)."""
    if d <= 0:
        raise ValueError("Dimension d must be positive.")
    return float((d * d * dtype_bytes) / (1024.0 * 1024.0))


# ==============================================================================
# 1. EXACT 5-STEP STANDARD PCA (Slide 27, 29 & 33 — For Dense Side-Features)
# ==============================================================================
class StandardPCA:
    """Exact 5-step covariance-eigendecomposition PCA following Dr. Doan's Slide 27 & Slide 33.

    Notation matching Slide 27:
      1. X_adj = X - mean(X)
      2. C = (1 / (n - 1)) * X_adj^T @ X_adj   (d x d symmetric covariance matrix)
      3. Solve C @ e_k = lambda_k * e_k        (sorted lambda_1 >= ... >= lambda_d >= 0)
      4. V = [e_1, ..., e_p] in R^{d x p}      (orthonormal columns: V^T @ V = I_p)
      5. Project: Z = Y^T = X_adj @ V in R^{n x p}
         Reconstruct (Slide 33): X_comp = Z @ V^T + mean(X)
    """

    def __init__(self, n_components: int | float | None = None) -> None:
        """Initialize PCA.

        Args:
            n_components:
              - `int` >= 1: fixed number of principal components p.
              - `float` in (0, 1): minimum cumulative explained variance ratio (e.g. 0.85 per Slide 29).
              - `None`: keep all d components.
        """
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.covariance_: np.ndarray | None = None
        self.eigenvalues_all_: np.ndarray | None = None
        self.explained_variance_ratio_all_: np.ndarray | None = None
        self.cumulative_variance_ratio_: np.ndarray | None = None
        self.components_: np.ndarray | None = None  # Matrix V of shape (d, p) per Slide 27
        self.p_: int = 0

    def fit(self, X: np.ndarray) -> "StandardPCA":
        """Execute Steps 1–4 of Slide 27 on dense feature matrix X of shape (n, d)."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] < 2:
            raise ValueError("X must be a 2D array with at least 2 samples.")

        n, d = X_arr.shape
        # Step 1: Adjust data to center of gravity
        self.mean_ = X_arr.mean(axis=0)
        X_adj = X_arr - self.mean_

        # Step 2: Sample covariance matrix C (d x d)
        self.covariance_ = (X_adj.T @ X_adj) / float(n - 1)

        # Step 3: Orthonormal eigendecomposition of symmetric matrix C
        eigvals, eigvecs = np.linalg.eigh(self.covariance_)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        # Deterministic sign convention: largest-magnitude entry in each eigenvector is positive
        max_abs_rows = np.argmax(np.abs(eigvecs), axis=0)
        signs = np.sign(eigvecs[max_abs_rows, np.arange(d)])
        signs[signs == 0.0] = 1.0
        eigvecs *= signs

        total_var = float(np.sum(eigvals))
        ratios = eigvals / total_var if total_var > 1e-15 else np.zeros_like(eigvals)
        cum_ratios = np.cumsum(ratios)

        self.eigenvalues_all_ = eigvals
        self.explained_variance_ratio_all_ = ratios
        self.cumulative_variance_ratio_ = cum_ratios

        # Step 4: Select p principal components (Slide 27 & Slide 29)
        if self.n_components is None:
            p = d
        elif isinstance(self.n_components, (float, np.floating)) and 0.0 < float(self.n_components) < 1.0:
            p = int(np.searchsorted(cum_ratios, float(self.n_components)) + 1)
            p = min(max(p, 1), d)
        else:
            p = int(self.n_components)
            if p < 1 or p > d:
                raise ValueError(f"n_components={p} must be in [1, {d}].")

        self.p_ = p
        self.components_ = eigvecs[:, :p]  # V in R^{d x p}
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Step 5 (Slide 27): Project X onto R^p -> returns Y^T = X_adj @ V of shape (n, p)."""
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Call fit(X) before transform(X).")
        X_adj = np.asarray(X, dtype=np.float64) - self.mean_
        return X_adj @ self.components_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit PCA on X and return projected (n, p) coordinates."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Slide 33: Reconstruct X_comp = (V @ Y)^T + mean(X) = Z @ V^T + mean(X)."""
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Call fit(X) before inverse_transform(Z).")
        Z_arr = np.asarray(Z, dtype=np.float64)
        return (Z_arr @ self.components_.T) + self.mean_


# ==============================================================================
# 2. SPARSE TRUNCATED SVD COLLABORATIVE FILTERING (Slides 35–38 & Sarwar 2000)
# ==============================================================================
class TruncatedSVDRecommender:
    """Model-Based Collaborative Filtering via Sparse Mean-Centered Truncated SVD.

    Solves Slide 34's high-dimensional bottleneck (d ~ 10^4) without forming C (d x d):
      1. Mean-center observed ratings per user while keeping unobserved entries at 0 in CSR format:
           R_tilde[u, i] = r_{u, i} - bar_r_u   for (u, i) in Omega
      2. Compute rank-p Truncated SVD via Lanczos iteration (`scipy.sparse.linalg.svds`):
           R_tilde ≈ U_p @ diag(sigma_1..sigma_p) @ V_p^T
      3. Build balanced latent embeddings in R^p:
           P = U_p * sqrt(Sigma_p)  (N x p User Embeddings)
           Q = V_p * sqrt(Sigma_p)  (M x p Item Embeddings)
      4. Predict missing rating in O(p) time:
           r_hat(u, i) = clip(bar_r_u + P[u] . Q[i], 1.0, 5.0)
    """

    def __init__(
        self,
        n_components: int = 32,
        rating_scale: tuple[float, float] = (1.0, 5.0),
        random_state: int = 42,
    ) -> None:
        self.n_components = int(n_components)
        self.rating_scale = rating_scale
        self.random_state = int(random_state)

        self.user_means_: np.ndarray | None = None
        self.global_mean_: float = 3.0
        self.U_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.Vt_: np.ndarray | None = None
        self.user_embeddings_: np.ndarray | None = None
        self.item_embeddings_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.total_explained_variance_: float = 0.0

    def fit(self, R_train: csr_matrix) -> "TruncatedSVDRecommender":
        """Fit rank-p Truncated SVD directly on sparse CSR rating matrix R_train (N x M)."""
        R_csr = R_train.tocsr().astype(np.float64, copy=True)
        n_users, n_items = R_csr.shape
        max_rank = min(n_users, n_items) - 1
        if max_rank < 1:
            raise ValueError(f"Matrix shape {R_csr.shape} is too small for Truncated SVD.")

        p = min(self.n_components, max_rank)
        self.global_mean_ = float(R_csr.data.mean()) if R_csr.nnz > 0 else 3.0
        self.user_means_ = compute_sparse_row_means(R_csr)

        # Build sparse mean-centered residual matrix R_tilde preserving exact nnz sparsity!
        R_tilde = R_csr.copy()
        row_indices = np.repeat(np.arange(n_users), np.diff(R_tilde.indptr))
        R_tilde.data -= self.user_means_[row_indices]

        total_frobenius_sq = float(np.sum(R_tilde.data ** 2))

        rng = np.random.default_rng(self.random_state)
        v0 = rng.standard_normal(min(n_users, n_items))
        u, s, vt = svds(R_tilde, k=p, v0=v0)

        # svds returns singular values in ascending order -> reverse to descending (sigma_1 >= ... >= sigma_p)
        order = np.argsort(s)[::-1]
        u = u[:, order]
        s = np.maximum(s[order], 0.0)
        vt = vt[order, :]

        # Deterministic sign alignment on right-singular vectors
        max_cols = np.argmax(np.abs(vt), axis=1)
        signs = np.sign(vt[np.arange(p), max_cols])
        signs[signs == 0.0] = 1.0
        u *= signs[None, :]
        vt *= signs[:, None]

        sqrt_s = np.sqrt(s)
        self.U_ = u
        self.singular_values_ = s
        self.Vt_ = vt
        self.user_embeddings_ = (u * sqrt_s[None, :]).astype(np.float32)
        self.item_embeddings_ = (vt.T * sqrt_s[None, :]).astype(np.float32)

        if total_frobenius_sq > 1e-15:
            self.explained_variance_ratio_ = (s ** 2) / total_frobenius_sq
        else:
            self.explained_variance_ratio_ = np.zeros_like(s)
        self.total_explained_variance_ = float(np.sum(self.explained_variance_ratio_))
        return self

    def predict_one(self, u: int, i: int) -> float:
        """Predict rating for a single (user_idx, item_idx) pair in O(p)."""
        if self.user_embeddings_ is None or self.item_embeddings_ is None or self.user_means_ is None:
            raise RuntimeError("Call fit(R_train) before predict_one().")

        n_users, _ = self.user_embeddings_.shape
        n_items, _ = self.item_embeddings_.shape
        if u < 0 or u >= n_users:
            return float(self.global_mean_)
        if i < 0 or i >= n_items:
            return float(np.clip(self.user_means_[u], self.rating_scale[0], self.rating_scale[1]))

        pred = float(self.user_means_[u]) + float(np.dot(self.user_embeddings_[u], self.item_embeddings_[i]))
        return float(np.clip(pred, self.rating_scale[0], self.rating_scale[1]))

    def predict_batch(self, user_indices: np.ndarray, item_indices: np.ndarray) -> np.ndarray:
        """Vectorized O(batch_size * p) prediction for arrays of (user_idx, item_idx) pairs."""
        if self.user_embeddings_ is None or self.item_embeddings_ is None or self.user_means_ is None:
            raise RuntimeError("Call fit(R_train) before predict_batch().")

        u_arr = np.asarray(user_indices, dtype=np.int64).ravel()
        i_arr = np.asarray(item_indices, dtype=np.int64).ravel()
        if u_arr.size != i_arr.size:
            raise ValueError("user_indices and item_indices must have identical length.")

        n_users = self.user_embeddings_.shape[0]
        n_items = self.item_embeddings_.shape[0]
        preds = np.full(u_arr.size, self.global_mean_, dtype=np.float64)

        valid_u = (u_arr >= 0) & (u_arr < n_users)
        valid_both = valid_u & (i_arr >= 0) & (i_arr < n_items)
        only_u = valid_u & (~valid_both)

        if np.any(only_u):
            preds[only_u] = self.user_means_[u_arr[only_u]]

        if np.any(valid_both):
            ub = u_arr[valid_both]
            ib = i_arr[valid_both]
            dots = np.sum(
                self.user_embeddings_[ub].astype(np.float64) * self.item_embeddings_[ib].astype(np.float64),
                axis=1,
            )
            preds[valid_both] = self.user_means_[ub] + dots

        return np.clip(preds, self.rating_scale[0], self.rating_scale[1])

    def export_embeddings(self, output_path: str | Path) -> Path:
        """Save standardized `.npz` embeddings fulfilling Minh Hoàng's Phase 2 handoff contract."""
        if (
            self.user_embeddings_ is None
            or self.item_embeddings_ is None
            or self.singular_values_ is None
            or self.user_means_ is None
        ):
            raise RuntimeError("Call fit(R_train) before export_embeddings().")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            user_embeddings=self.user_embeddings_,
            item_embeddings=self.item_embeddings_,
            singular_values=self.singular_values_.astype(np.float32),
            user_means=self.user_means_.astype(np.float32),
        )
        return out


def run_svd_pca_pipeline(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for WBS-12..16 full Amazon 10-core dimensionality reduction experiments."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"WBS-03 StandardPCA & TruncatedSVDRecommender core is ready! "
        f"TODO (Minh Hoàng - WBS-12..16): Run p={config['dimensionality_reduction']['svd_components_grid']} on Amazon 10-core."
    )
