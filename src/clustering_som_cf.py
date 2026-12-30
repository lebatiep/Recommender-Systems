"""Module 3A: 1-Way Clustering (K-Means++, DBSCAN) & Topological SOM Collaborative Filtering.

Owners:
  - WBS-04 (Theory & Core Algorithms — K-Means++, DBSCAN, Kohonen SOM 2D & Cluster-CF): Khải Điệp (Reviewed by Leader Tiệp)
  - WBS-17..21 (Full Amazon 10-Core Original vs. SVD Clustering Benchmark & U-Matrix Plots): Khải Điệp

Slide & Literature References:
  - Data Mining: Clustering (Dr. Nhat-Quang Doan, 51 slides) & Labwork 2 - Clustering
    * Slide 8: Amazon Cell Phones and Accessories clustering recommender application
    * Slides 23–26: DBSCAN (epsilon-neighborhood, minPts, Core / Border / Noise = -1)
    * Slides 27–34: K-Means Theta(Knt), Quantization Error & K-Means++ initialization
    * Slides 35–42: Self-Organizing Map (SOM) 2D lattice, BMU & Winner-take-most update
  - Survey Paper: Su & Khoshgoftaar (2009), Section 3 (Clustering-based CF)
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

from .config_loader import load_config
from .memory_cf import compute_sparse_row_means


# ==============================================================================
# 1. CENTROID-BASED CLUSTERING: K-MEANS & K-MEANS++ (Slides 27–34 & Labwork 2)
# ==============================================================================
class KMeansClusterer:
    """K-Means Clustering supporting both Random restarts and K-Means++ D^2 seeding.

    Implements Algorithm 2 on Slide 28 of Dr. Doan's Clustering lecture with empty-cluster
    recovery and multi-run inertia selection (`n_init`).
    """

    def __init__(
        self,
        n_clusters: int = 10,
        init: Literal["kmeans++", "random"] = "kmeans++",
        n_init: int = 10,
        max_iter: int = 100,
        tol: float = 1e-5,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.init = init
        self.n_init = max(1, int(n_init))
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = int(random_state)

        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = float("inf")
        self.n_iter_: int = 0

    def _init_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_samples, n_features = X.shape
        K = self.n_clusters
        if self.init == "random":
            idx = rng.choice(n_samples, size=K, replace=False)
            return X[idx].copy()

        # K-Means++ seeding: pick subsequent centers with probability proportional to D(x)^2
        centroids = np.empty((K, n_features), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centroids[0] = X[first_idx]
        closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)

        for c_id in range(1, K):
            total_sq = float(np.sum(closest_dist_sq))
            if total_sq <= 1e-15:
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = closest_dist_sq / total_sq
                next_idx = int(rng.choice(n_samples, p=probs))
            centroids[c_id] = X[next_idx]
            new_dist_sq = np.sum((X - centroids[c_id]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

        return centroids

    def fit(self, X: np.ndarray) -> "KMeansClusterer":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] < self.n_clusters:
            raise ValueError(f"X shape {X_arr.shape} invalid for n_clusters={self.n_clusters}.")

        rng = np.random.default_rng(self.random_state)
        best_inertia = float("inf")
        best_centroids = None
        best_labels = None
        best_iter = 0

        for _ in range(self.n_init):
            centroids = self._init_centroids(X_arr, rng)
            labels = np.zeros(X_arr.shape[0], dtype=np.int32)
            it_count = 0

            for it in range(1, self.max_iter + 1):
                it_count = it
                # Step 4 (Slide 28): k = argmin ||x_i - w_k||^2
                dist_sq = cdist(X_arr, centroids, metric="sqeuclidean")
                labels = np.argmin(dist_sq, axis=1).astype(np.int32)

                # Step 8 (Slide 28): update prototype w_k = (1 / n_k) * sum x_j
                new_centroids = np.empty_like(centroids)
                for k in range(self.n_clusters):
                    members = X_arr[labels == k]
                    if members.shape[0] > 0:
                        new_centroids[k] = members.mean(axis=0)
                    else:
                        # Re-seed empty cluster to farthest sample
                        farthest_idx = int(np.argmax(np.min(dist_sq, axis=1)))
                        new_centroids[k] = X_arr[farthest_idx]

                shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
                centroids = new_centroids
                if shift <= self.tol:
                    break

            final_dist_sq = cdist(X_arr, centroids, metric="sqeuclidean")
            labels = np.argmin(final_dist_sq, axis=1).astype(np.int32)
            inertia = float(np.sum(final_dist_sq[np.arange(X_arr.shape[0]), labels]))

            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
                best_iter = it_count

        self.centroids_ = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_iter
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("Call fit(X) before predict(X).")
        X_arr = np.asarray(X, dtype=np.float64)
        return np.argmin(cdist(X_arr, self.centroids_, metric="sqeuclidean"), axis=1).astype(np.int32)


# ==============================================================================
# 2. DENSITY-BASED CLUSTERING: DBSCAN (Slides 23–26 — Outlier/Noise Filtering)
# ==============================================================================
class DBSCANClusterer:
    """Density-Based Spatial Clustering of Applications with Noise (Slides 23–26).

    Classifies points into Core, Border, and Noise (`label = -1`).
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        if eps <= 0.0 or min_samples < 1:
            raise ValueError("eps must be > 0 and min_samples >= 1.")
        self.eps = float(eps)
        self.min_samples = int(min_samples)

        self.labels_: np.ndarray | None = None
        self.core_sample_mask_: np.ndarray | None = None
        self.n_clusters_: int = 0

    def fit(self, X: np.ndarray) -> "DBSCANClusterer":
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        if n == 0:
            raise ValueError("X cannot be empty.")

        dists = cdist(X_arr, X_arr, metric="euclidean")
        neighborhoods = [np.flatnonzero(dists[i] <= self.eps) for i in range(n)]
        is_core = np.array([nbrs.size >= self.min_samples for nbrs in neighborhoods], dtype=bool)

        UNVISITED = -2
        NOISE = -1
        labels = np.full(n, UNVISITED, dtype=np.int32)
        cluster_id = 0

        for i in range(n):
            if labels[i] != UNVISITED:
                continue
            if not is_core[i]:
                labels[i] = NOISE
                continue

            # Start a new density-connected cluster from core object x_i (Slide 26)
            labels[i] = cluster_id
            queue: deque[int] = deque(int(j) for j in neighborhoods[i] if j != i)

            while queue:
                curr = queue.popleft()
                if labels[curr] == NOISE:
                    labels[curr] = cluster_id  # Border point absorbed by core object
                if labels[curr] != UNVISITED:
                    continue
                labels[curr] = cluster_id
                if is_core[curr]:
                    for nxt in neighborhoods[curr]:
                        if labels[nxt] in (UNVISITED, NOISE):
                            queue.append(int(nxt))

            cluster_id += 1

        self.labels_ = labels
        self.core_sample_mask_ = is_core
        self.n_clusters_ = cluster_id
        return self


# ==============================================================================
# 3. SELF-ORGANIZING MAP (KOHONEN 2D TOPOLOGICAL LATTICE — Slides 35–42)
# ==============================================================================
class SelfOrganizingMap2D:
    """2D Kohonen Self-Organizing Map (SOM) following Dr. Nhat-Quang Doan's Slides 35–42.

    4-Step Learning Rule:
      1. 2D grid of S = H * W neurons with fixed grid coordinates g_r = (row, col) and weights w_r in R^d.
      2. BMU Assignment (Slide 40): k* = argmin_k ||x_i - w_k||^2.
      3. Winner-take-most Update (Slide 41):
           w_r <- w_r + alpha(t) * exp(-||g_r - g_{k*}||^2 / (2 * sigma(t)^2)) * (x_i - w_r)
      4. Decay alpha(t) and sigma(t) across iterations until topological convergence.
    """

    def __init__(
        self,
        grid_height: int = 10,
        grid_width: int = 10,
        sigma_init: float = 1.5,
        sigma_final: float = 0.3,
        lr_init: float = 0.5,
        lr_final: float = 0.01,
        n_iterations: int = 3000,
        random_state: int = 42,
    ) -> None:
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        self.sigma_init = float(sigma_init)
        self.sigma_final = float(sigma_final)
        self.lr_init = float(lr_init)
        self.lr_final = float(lr_final)
        self.n_iterations = int(n_iterations)
        self.random_state = int(random_state)

        self.n_neurons = self.grid_height * self.grid_width
        rows, cols = np.meshgrid(
            np.arange(self.grid_height, dtype=np.float64),
            np.arange(self.grid_width, dtype=np.float64),
            indexing="ij",
        )
        # Grid coordinates of shape (S, 2) and precomputed pairwise squared grid distances (S, S)
        self.grid_coords_ = np.column_stack([rows.ravel(), cols.ravel()])
        self.grid_dist_sq_ = cdist(self.grid_coords_, self.grid_coords_, metric="sqeuclidean")

        self.weights_: np.ndarray | None = None  # Shape (S, d)
        self.bmu_labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "SelfOrganizingMap2D":
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        if n_samples == 0:
            raise ValueError("X cannot be empty.")

        rng = np.random.default_rng(self.random_state)
        # Initialize neuron prototypes by sampling from X with small jitter so all neurons are distinct
        sample_idx = rng.choice(n_samples, size=self.n_neurons, replace=(n_samples < self.n_neurons))
        weights = X_arr[sample_idx].copy() + rng.normal(0.0, 1e-4, size=(self.n_neurons, n_features))

        T = max(1, self.n_iterations)
        sigma_ratio = max(self.sigma_final / max(self.sigma_init, 1e-6), 1e-6)

        for t in range(T):
            frac = t / float(T)
            lr_t = self.lr_init + (self.lr_final - self.lr_init) * frac
            sigma_t = self.sigma_init * (sigma_ratio ** frac)

            x_i = X_arr[int(rng.integers(0, n_samples))]
            # Step 2 (Slide 40): Find BMU k* = argmin ||x_i - w_k||^2
            diff = x_i[None, :] - weights
            bmu_idx = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))

            # Step 3 (Slide 41): Winner-take-most Gaussian neighborhood update
            h = np.exp(-self.grid_dist_sq_[bmu_idx] / (2.0 * sigma_t * sigma_t))
            weights += (lr_t * h)[:, None] * diff

        self.weights_ = weights
        self.bmu_labels_ = self.predict(X_arr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign each sample in X to its flat BMU neuron index in [0, H*W - 1]."""
        if self.weights_ is None:
            raise RuntimeError("Call fit(X) before predict(X).")
        X_arr = np.asarray(X, dtype=np.float64)
        return np.argmin(cdist(X_arr, self.weights_, metric="sqeuclidean"), axis=1).astype(np.int32)

    def bmu_to_grid_rc(self, bmu_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert flat BMU indices into 2D `(row, col)` coordinates on the H x W lattice."""
        idx = np.asarray(bmu_indices, dtype=np.int32)
        return idx // self.grid_width, idx % self.grid_width

    def get_moore_neighbor_neurons(self, bmu_idx: int, radius: int = 1) -> np.ndarray:
        """Return flat indices of BMU and surrounding `(2*radius+1) x (2*radius+1)` grid cells."""
        r0, c0 = divmod(int(bmu_idx), self.grid_width)
        r_min, r_max = max(0, r0 - radius), min(self.grid_height - 1, r0 + radius)
        c_min, c_max = max(0, c0 - radius), min(self.grid_width - 1, c0 + radius)
        neighbors = [
            r * self.grid_width + c
            for r in range(r_min, r_max + 1)
            for c in range(c_min, c_max + 1)
        ]
        return np.array(neighbors, dtype=np.int32)

    def compute_umatrix(self) -> np.ndarray:
        """Compute the (H, W) Unified Distance Matrix (mean distance to 4-connected grid neighbors)."""
        if self.weights_ is None:
            raise RuntimeError("Call fit(X) before compute_umatrix().")
        W_grid = self.weights_.reshape(self.grid_height, self.grid_width, -1)
        umat = np.zeros((self.grid_height, self.grid_width), dtype=np.float64)

        for r in range(self.grid_height):
            for c in range(self.grid_width):
                dists = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.grid_height and 0 <= nc < self.grid_width:
                        dists.append(float(np.linalg.norm(W_grid[r, c] - W_grid[nr, nc])))
                umat[r, c] = float(np.mean(dists)) if dists else 0.0
        return umat

    def compute_hit_map(self, X: np.ndarray) -> np.ndarray:
        """Return (H, W) integer count matrix of how many samples map to each BMU neuron."""
        bmus = self.predict(X)
        counts = np.bincount(bmus, minlength=self.n_neurons)
        return counts.reshape(self.grid_height, self.grid_width)


# ==============================================================================
# 4. 1-WAY CLUSTER-BASED & TOPOLOGICAL SOM COLLABORATIVE FILTERING
# ==============================================================================
class ClusterBasedCF:
    """Scalable User-Based CF restricting neighbor search via K-Means++ or 2D SOM topology.

    Mechanism (Slide 8 & Su 2009):
      - Groups users offline on low-dimensional SVD embeddings `user_embeddings` (N x p).
      - At prediction time for `(u, i)`:
        * `backend="kmeans"`: restricts candidate raters of item `i` to users in `u`'s cluster.
        * `backend="som"`: restricts candidate raters of item `i` to users in `u`'s BMU cell;
          if fewer than `min_candidates` rated `i` in that cell, smoothly expands search to
          the 8 surrounding 2D grid cells (`Moore radius = 1`), solving K-Means boundary recall loss!
      - Scores candidates by cosine similarity in the latent space and predicts via mean-centered deviation.
    """

    def __init__(
        self,
        backend: Literal["kmeans", "som"] = "kmeans",
        n_clusters: int = 10,
        som_grid: tuple[int, int] = (8, 8),
        som_iterations: int = 3000,
        k_neighbors: int = 20,
        min_candidates: int = 3,
        rating_scale: tuple[float, float] = (1.0, 5.0),
        random_state: int = 42,
    ) -> None:
        self.backend = backend
        self.n_clusters = int(n_clusters)
        self.som_grid = som_grid
        self.som_iterations = int(som_iterations)
        self.k_neighbors = int(k_neighbors)
        self.min_candidates = int(min_candidates)
        self.rating_scale = rating_scale
        self.random_state = int(random_state)

        self.R_csr_: csr_matrix | None = None
        self.R_csc_: Any = None
        self.user_means_: np.ndarray | None = None
        self.global_mean_: float = 3.0
        self.normed_embeddings_: np.ndarray | None = None
        self.user_cluster_labels_: np.ndarray | None = None
        self.kmeans_: KMeansClusterer | None = None
        self.som_: SelfOrganizingMap2D | None = None

    def fit(self, R_train: csr_matrix, user_embeddings: np.ndarray) -> "ClusterBasedCF":
        """Cluster users in `user_embeddings` (N x p) space and index sparse ratings `R_train`."""
        self.R_csr_ = R_train.tocsr().astype(np.float64)
        self.R_csc_ = self.R_csr_.tocsc()
        self.global_mean_ = float(self.R_csr_.data.mean()) if self.R_csr_.nnz > 0 else 3.0
        self.user_means_ = compute_sparse_row_means(self.R_csr_)

        emb = np.asarray(user_embeddings, dtype=np.float64)
        if emb.shape[0] != self.R_csr_.shape[0]:
            raise ValueError("user_embeddings row count must equal n_users in R_train.")

        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms <= 1e-12] = 1.0
        self.normed_embeddings_ = emb / norms

        if self.backend == "kmeans":
            self.kmeans_ = KMeansClusterer(
                n_clusters=self.n_clusters,
                init="kmeans++",
                n_init=5,
                random_state=self.random_state,
            ).fit(emb)
            self.user_cluster_labels_ = self.kmeans_.labels_
        elif self.backend == "som":
            self.som_ = SelfOrganizingMap2D(
                grid_height=self.som_grid[0],
                grid_width=self.som_grid[1],
                n_iterations=self.som_iterations,
                random_state=self.random_state,
            ).fit(emb)
            self.user_cluster_labels_ = self.som_.bmu_labels_
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

        return self

    def predict_one(self, u: int, i: int) -> float:
        """Predict rating for `(u, i)` searching strictly within `u`'s cluster / SOM neighborhood."""
        if (
            self.R_csr_ is None
            or self.user_means_ is None
            or self.normed_embeddings_ is None
            or self.user_cluster_labels_ is None
        ):
            raise RuntimeError("Call fit(R_train, user_embeddings) before predict_one().")

        n_users, n_items = self.R_csr_.shape
        if u < 0 or u >= n_users:
            return float(self.global_mean_)
        base = float(self.user_means_[u])
        if i < 0 or i >= n_items:
            return float(np.clip(base, self.rating_scale[0], self.rating_scale[1]))

        col_start, col_end = self.R_csc_.indptr[i], self.R_csc_.indptr[i + 1]
        raters = self.R_csc_.indices[col_start:col_end]
        ratings = self.R_csc_.data[col_start:col_end]

        not_self = raters != u
        raters = raters[not_self]
        ratings = ratings[not_self]
        if raters.size == 0:
            return float(np.clip(base, self.rating_scale[0], self.rating_scale[1]))

        target_cid = int(self.user_cluster_labels_[u])
        rater_cids = self.user_cluster_labels_[raters]

        if self.backend == "kmeans":
            in_group = rater_cids == target_cid
            if np.any(in_group):
                raters = raters[in_group]
                ratings = ratings[in_group]
        else:  # backend == "som"
            assert self.som_ is not None
            in_bmu = rater_cids == target_cid
            if int(np.sum(in_bmu)) >= self.min_candidates:
                raters = raters[in_bmu]
                ratings = ratings[in_bmu]
            else:
                # Expand smoothly to 3x3 Moore neighborhood on the 2D SOM grid!
                moore_cells = self.som_.get_moore_neighbor_neurons(target_cid, radius=1)
                in_moore = np.isin(rater_cids, moore_cells)
                if np.any(in_moore):
                    raters = raters[in_moore]
                    ratings = ratings[in_moore]

        sims = self.normed_embeddings_[raters] @ self.normed_embeddings_[u]
        nz = np.abs(sims) > 1e-12
        if not np.any(nz):
            return float(np.clip(base, self.rating_scale[0], self.rating_scale[1]))

        raters = raters[nz]
        ratings = ratings[nz]
        sims = sims[nz]

        if sims.size > self.k_neighbors:
            top_idx = np.argpartition(-np.abs(sims), self.k_neighbors)[: self.k_neighbors]
            raters = raters[top_idx]
            ratings = ratings[top_idx]
            sims = sims[top_idx]

        denom = float(np.sum(np.abs(sims)))
        if denom <= 1e-12:
            pred = base
        else:
            pred = base + float(np.dot(sims, ratings - self.user_means_[raters])) / denom

        return float(np.clip(pred, self.rating_scale[0], self.rating_scale[1]))

    def predict_batch(self, user_indices: np.ndarray, item_indices: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(user_indices, dtype=np.int64).ravel()
        i_arr = np.asarray(item_indices, dtype=np.int64).ravel()
        if u_arr.size != i_arr.size:
            raise ValueError("user_indices and item_indices must have equal length.")
        return np.array([self.predict_one(int(u), int(i)) for u, i in zip(u_arr, i_arr)], dtype=np.float64)


def export_cluster_assignments(
    output_path: str | Path,
    user_kmeans_labels: np.ndarray,
    item_kmeans_labels: np.ndarray,
    user_som_bmu: np.ndarray,
    user_dbscan_noise_mask: np.ndarray,
) -> Path:
    """Save standardized `.npz` cluster assignments fulfilling Khải Điệp's Phase 3A handoff contract."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        user_kmeans_labels=np.asarray(user_kmeans_labels, dtype=np.int32),
        item_kmeans_labels=np.asarray(item_kmeans_labels, dtype=np.int32),
        user_som_bmu=np.asarray(user_som_bmu, dtype=np.int32),
        user_dbscan_noise_mask=np.asarray(user_dbscan_noise_mask, dtype=bool),
    )
    return out


def run_clustering_som_pipeline(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for WBS-17..21 full Amazon 10-core Original vs. SVD clustering experiments."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"WBS-04 KMeansClusterer, DBSCANClusterer, SelfOrganizingMap2D & ClusterBasedCF core is ready! "
        f"TODO (Khải Điệp - WBS-17..21): Sweep K={config['clustering']['kmeans_k_grid']} & SOM on Amazon 10-core."
    )
