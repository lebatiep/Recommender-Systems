"""Module 1B: Memory-Based Collaborative Filtering & Similarity Measures (WBS-02 & WBS-11).

Owners:
  - WBS-02 (Mathematical Foundations & Similarity Core): Trung Dũng (Reviewed by Leader Tiệp)
  - WBS-11 (Full Amazon K-Core Experimental Benchmark): Trung Dũng

Slide & Literature References:
  - Chapter 2: Data Preparation & Analysis (Slide 20: Euclidean, Manhattan, Cosine Similarity)
  - Data Mining: Statistics & Dimensionality Reduction (Slides 8–16: Mean, Variance, Covariance, Pearson)
  - Classification I (Slides 17–19: k-NN non-parametric voting & O(N^2 M) testing cost)
  - Survey Paper: X. Su & T. M. Khoshgoftaar (2009), Section 2 (User-based, Item-based, Adjusted Cosine)
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.sparse import csr_matrix

from .config_loader import load_config

SimilarityType = Literal["cosine", "pearson", "adjusted_cosine"]
CFMode = Literal["user", "item"]


# ==============================================================================
# 1. PAIRWISE CO-RATED SIMILARITY FUNCTIONS (Exact Equations for WBS-02)
# ==============================================================================
def corated_cosine_similarity(
    u_ratings: np.ndarray,
    v_ratings: np.ndarray,
    min_common: int = 1,
) -> float:
    """Compute Cosine Similarity strictly over co-rated (non-NaN / >0) entries.

    Formula (Slide 20, Ch.2 Data Prep & Su 2009):
        s_cos(u, v) = sum_{i in I_{u,v}} (r_{u,i} * r_{v,i})
                      / (sqrt(sum r_{u,i}^2) * sqrt(sum r_{v,i}^2))
    Missing entries must be encoded as `0.0` or `np.nan`.
    """
    u = np.asarray(u_ratings, dtype=np.float64).ravel()
    v = np.asarray(v_ratings, dtype=np.float64).ravel()
    mask = (~np.isnan(u)) & (~np.isnan(v)) & (u > 0.0) & (v > 0.0)
    n_common = int(np.sum(mask))
    if n_common < min_common:
        return 0.0

    u_co = u[mask]
    v_co = v[mask]
    denom = float(np.linalg.norm(u_co) * np.linalg.norm(v_co))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(u_co, v_co) / denom)


def corated_pearson_similarity(
    u_ratings: np.ndarray,
    v_ratings: np.ndarray,
    min_common: int = 2,
    shrinkage: float = 0.0,
) -> float:
    """Compute Pearson Correlation Coefficient (PCC) strictly over co-rated entries.

    Formula (Slide 16, Statistics & Su 2009 Eq. 2):
        s_pearson(u, v) = sum_{i in I_{u,v}} (r_{u,i} - bar_r_u)(r_{v,i} - bar_r_v)
                          / (sqrt(sum (r_{u,i} - bar_r_u)^2) * sqrt(sum (r_{v,i} - bar_r_v)^2))

    Optional `shrinkage` (beta >= 0) applies significance weighting n / (n + beta)
    so pairs sharing only 2 co-rated items do not artificially dominate with +/-1.0.
    """
    u = np.asarray(u_ratings, dtype=np.float64).ravel()
    v = np.asarray(v_ratings, dtype=np.float64).ravel()
    mask = (~np.isnan(u)) & (~np.isnan(v)) & (u > 0.0) & (v > 0.0)
    n_common = int(np.sum(mask))
    if n_common < min_common:
        return 0.0

    u_co = u[mask] - np.mean(u[mask])
    v_co = v[mask] - np.mean(v[mask])
    denom = float(np.linalg.norm(u_co) * np.linalg.norm(v_co))
    if denom <= 1e-12:
        return 0.0

    sim = float(np.dot(u_co, v_co) / denom)
    if shrinkage > 0.0:
        sim *= n_common / (n_common + shrinkage)
    return sim


# ==============================================================================
# 2. VECTORIZED SPARSE SIMILARITY MATRICES FOR LARGE DATASETS (Amazon K-Core)
# ==============================================================================
def compute_sparse_row_means(R: csr_matrix) -> np.ndarray:
    """Compute mean observed rating for every row (user) of a CSR sparse matrix R.

    Unobserved zeros in the sparse structure are strictly excluded from the average.
    """
    R_csr = R.tocsr().astype(np.float64)
    row_counts = np.diff(R_csr.indptr)
    row_sums = np.asarray(R_csr.sum(axis=1)).ravel()
    global_mean = float(R_csr.data.mean()) if R_csr.nnz > 0 else 3.0

    means = np.full(R_csr.shape[0], global_mean, dtype=np.float64)
    nonzero_rows = row_counts > 0
    means[nonzero_rows] = row_sums[nonzero_rows] / row_counts[nonzero_rows]
    return means


def compute_sparse_similarity_matrix(
    R: csr_matrix,
    mode: CFMode = "user",
    similarity: SimilarityType = "pearson",
    shrinkage: float = 10.0,
) -> np.ndarray:
    """Compute dense pairwise User-User (N x N) or Item-Item (M x M) similarity matrix from sparse R.

    - `mode="user", similarity="cosine"`: L2-normalized sparse dot product across observed ratings.
    - `mode="user", similarity="pearson"`: Row mean-centered sparse dot product with significance shrinkage.
    - `mode="item", similarity="adjusted_cosine"`: Subtracts each USER's mean rating bar_r_u from non-zero
      entries first, then computes column-wise Cosine similarity across items (Sarwar et al., 2001).
    - `mode="item", similarity="pearson"`: Subtracts each ITEM's mean rating bar_r_i from non-zero entries,
      then computes column-wise Cosine similarity.
    """
    R_csr = R.tocsr().astype(np.float64, copy=True)
    user_means = compute_sparse_row_means(R_csr)

    if mode == "user":
        work = R_csr.copy()
        if similarity in ("pearson", "adjusted_cosine"):
            # Subtract each user's mean rating strictly at observed non-zero entries
            row_idx = np.repeat(np.arange(work.shape[0]), np.diff(work.indptr))
            work.data -= user_means[row_idx]
    elif mode == "item":
        if similarity == "adjusted_cosine":
            # Subtract USER mean bar_r_u before transposing to Item x User
            work_u = R_csr.copy()
            row_idx = np.repeat(np.arange(work_u.shape[0]), np.diff(work_u.indptr))
            work_u.data -= user_means[row_idx]
            work = work_u.T.tocsr()
        elif similarity == "pearson":
            work = R_csr.T.tocsr()
            item_means = compute_sparse_row_means(work)
            row_idx = np.repeat(np.arange(work.shape[0]), np.diff(work.indptr))
            work.data -= item_means[row_idx]
        else:
            work = R_csr.T.tocsr()
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # L2-normalize each row of `work`
    sq = work.copy()
    sq.data **= 2
    norms = np.sqrt(np.asarray(sq.sum(axis=1)).ravel())
    inv_norms = np.zeros_like(norms)
    valid = norms > 1e-12
    inv_norms[valid] = 1.0 / norms[valid]

    row_idx = np.repeat(np.arange(work.shape[0]), np.diff(work.indptr))
    work.data *= inv_norms[row_idx]

    sim_matrix = (work @ work.T).toarray()

    if shrinkage > 0.0:
        # Count co-rated overlaps n_common via binary indicator matrix B @ B^T
        B = (R_csr if mode == "user" else R_csr.T.tocsr()).copy()
        B.data = np.ones_like(B.data)
        co_counts = (B @ B.T).toarray()
        sim_matrix *= co_counts / (co_counts + shrinkage)

    np.fill_diagonal(sim_matrix, 0.0)
    return sim_matrix


# ==============================================================================
# 3. UNIFIED MEMORY-BASED CF PREDICTOR (User-KNN & Item-KNN)
# ==============================================================================
class MemoryBasedCF:
    """Memory-Based Top-k Collaborative Filtering (User-Based & Item-Based).

    Prediction rules (Su & Khoshgoftaar, 2009, Section 2.2):
      - User-Based Mean-Centered Prediction:
          r_hat(u, i) = bar_r_u + sum_{v in N_k(u; i)} s(u, v) * (r_{v, i} - bar_r_v)
                                  / sum_{v in N_k(u; i)} |s(u, v)|
      - Item-Based Mean-Centered Prediction:
          r_hat(u, i) = bar_r_i + sum_{j in N_k(i; u)} s(i, j) * (r_{u, j} - bar_r_j)
                                  / sum_{j in N_k(i; u)} |s(i, j)|
    """

    def __init__(
        self,
        mode: CFMode = "user",
        similarity: SimilarityType = "pearson",
        k: int = 20,
        shrinkage: float = 10.0,
        rating_scale: tuple[float, float] = (1.0, 5.0),
    ) -> None:
        self.mode = mode
        self.similarity = similarity
        self.k = int(k)
        self.shrinkage = float(shrinkage)
        self.rating_scale = rating_scale

        self.R_csr_: csr_matrix | None = None
        self.R_csc_: Any = None
        self.user_means_: np.ndarray | None = None
        self.item_means_: np.ndarray | None = None
        self.global_mean_: float = 3.0
        self.sim_matrix_: np.ndarray | None = None

    def fit(self, R_train: csr_matrix) -> "MemoryBasedCF":
        """Store sparse interaction history and precompute pairwise similarity matrix."""
        self.R_csr_ = R_train.tocsr().astype(np.float64)
        self.R_csc_ = self.R_csr_.tocsc()
        self.global_mean_ = float(self.R_csr_.data.mean()) if self.R_csr_.nnz > 0 else 3.0
        self.user_means_ = compute_sparse_row_means(self.R_csr_)
        self.item_means_ = compute_sparse_row_means(self.R_csr_.T.tocsr())
        self.sim_matrix_ = compute_sparse_similarity_matrix(
            self.R_csr_,
            mode=self.mode,
            similarity=self.similarity,
            shrinkage=self.shrinkage,
        )
        return self

    def predict_one(self, u: int, i: int) -> float:
        """Predict rating for a single (user_idx, item_idx) pair."""
        if self.R_csr_ is None or self.sim_matrix_ is None or self.user_means_ is None or self.item_means_ is None:
            raise RuntimeError("Call fit(R_train) before predict_one().")

        n_users, n_items = self.R_csr_.shape
        if u < 0 or u >= n_users or i < 0 or i >= n_items:
            return float(self.global_mean_)

        if self.mode == "user":
            base = float(self.user_means_[u])
            col_start, col_end = self.R_csc_.indptr[i], self.R_csc_.indptr[i + 1]
            cand_users = self.R_csc_.indices[col_start:col_end]
            cand_ratings = self.R_csc_.data[col_start:col_end]

            mask = cand_users != u
            cand_users = cand_users[mask]
            cand_ratings = cand_ratings[mask]
            if cand_users.size == 0:
                return float(np.clip(base, self.rating_scale[0], self.rating_scale[1]))

            sims = self.sim_matrix_[u, cand_users]
            # Keep non-zero similarities ranked by magnitude |s(u, v)| (allows anti-correlated Pearson neighbors!)
            nz = np.abs(sims) > 1e-12
            if not np.any(nz):
                return float(np.clip(base, self.rating_scale[0], self.rating_scale[1]))

            cand_users = cand_users[nz]
            cand_ratings = cand_ratings[nz]
            sims = sims[nz]

            if sims.size > self.k:
                top_idx = np.argpartition(-np.abs(sims), self.k)[: self.k]
                cand_users = cand_users[top_idx]
                cand_ratings = cand_ratings[top_idx]
                sims = sims[top_idx]

            denom = float(np.sum(np.abs(sims)))
            if denom <= 1e-12:
                pred = base
            else:
                deviations = cand_ratings - self.user_means_[cand_users]
                pred = base + float(np.dot(sims, deviations)) / denom

        else:  # mode == "item"
            base = float(self.item_means_[i])
            row_start, row_end = self.R_csr_.indptr[u], self.R_csr_.indptr[u + 1]
            cand_items = self.R_csr_.indices[row_start:row_end]
            cand_ratings = self.R_csr_.data[row_start:row_end]

            mask = cand_items != i
            cand_items = cand_items[mask]
            cand_ratings = cand_ratings[mask]
            if cand_items.size == 0:
                return float(np.clip(self.user_means_[u], self.rating_scale[0], self.rating_scale[1]))

            sims = self.sim_matrix_[i, cand_items]
            nz = np.abs(sims) > 1e-12
            if not np.any(nz):
                return float(np.clip(base, self.rating_scale[0], self.rating_scale[1]))

            cand_items = cand_items[nz]
            cand_ratings = cand_ratings[nz]
            sims = sims[nz]

            if sims.size > self.k:
                top_idx = np.argpartition(-np.abs(sims), self.k)[: self.k]
                cand_items = cand_items[top_idx]
                cand_ratings = cand_ratings[top_idx]
                sims = sims[top_idx]

            denom = float(np.sum(np.abs(sims)))
            if denom <= 1e-12:
                pred = base
            else:
                deviations = cand_ratings - self.item_means_[cand_items]
                pred = base + float(np.dot(sims, deviations)) / denom

        return float(np.clip(pred, self.rating_scale[0], self.rating_scale[1]))

    def predict_batch(self, user_indices: np.ndarray, item_indices: np.ndarray) -> np.ndarray:
        """Predict ratings for arrays of (user_idx, item_idx) test pairs."""
        u_arr = np.asarray(user_indices, dtype=np.int64).ravel()
        i_arr = np.asarray(item_indices, dtype=np.int64).ravel()
        if u_arr.size != i_arr.size:
            raise ValueError("user_indices and item_indices must have equal length.")
        return np.array([self.predict_one(int(u), int(i)) for u, i in zip(u_arr, i_arr)], dtype=np.float64)


def run_memory_cf_experiments(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for WBS-11 full Amazon 10-core benchmark (depends on WBS-07 & WBS-10)."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"WBS-02 similarity & MemoryBasedCF core is ready! "
        f"TODO (Trung Dũng - WBS-11): Run grid k={config['memory_cf']['neighbors_k']} once WBS-07..10 data splits exist."
    )
