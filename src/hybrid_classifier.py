"""Module 4: Feature Selection & Hybrid Cold-Start Classification (KNN, SVM, DT, RF).

Owners:
  - WBS-05 (Theory, Architecture & Core Feature Selection / Classification / Ensemble Engine): Thế Anh (Reviewed by Leader Tiệp)
  - WBS-26..30 (Full Amazon 10-Core Hybrid Dataset Fusion, 5-Fold CV & Cold-Start ROC-AUC Benchmark): Thế Anh

Slide & Literature References:
  - Survey Paper: Chen et al., IEEE Access #8506344 (2018) [Multi-Source Hybrid CF for Sparsity & Cold-Start]
  - Chapter 2: Feature Extraction & Selection (Slides 13–31: Variance Filter, Lasso L1, RF Importance)
  - Classification I & Lab I (Slides 9–19, 30–55: 5-Fold CV, k-NN, Soft-Margin Dual SVM & Kernels, ROC-AUC)
  - Classification II & Lab II (Slides 2–24: Binomial Ensemble Law, Decision Tree Entropy/IG, Random Forest K=100)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.spatial.distance import cdist

from .config_loader import load_config


# ==============================================================================
# 1. HYBRID FEATURE FUSION & STRATIFIED K-FOLD CV (WBS-05 / WBS-26 & Slide 14)
# ==============================================================================
def build_hybrid_feature_matrix(
    user_indices: np.ndarray,
    item_indices: np.ndarray,
    ratings: np.ndarray,
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    user_train_counts: np.ndarray,
    item_train_counts: np.ndarray,
    item_side_features: np.ndarray | None = None,
    user_cluster_labels: np.ndarray | None = None,
    bicluster_scores: np.ndarray | None = None,
    positive_threshold: float = 4.0,
    cold_start_max_interactions: int = 3,
) -> dict[str, Any]:
    """Fuse Collaborative Latent/Cluster/BiCluster signals with Content Side-Features.

    Implements the graceful fallback Hybrid CF vector x_(u, i) from WBS-05 Section 2:
      - When user/item is Warm: collaborative dot product, norms, and cluster/bicluster features dominate.
      - When user/item is Cold-Start (<= 3 train ratings): `is_cold_start` flag and `item_side_features`
        allow non-linear classifiers (SVM-RBF / Random Forest) to maintain high ROC-AUC.
    """
    u_idx = np.asarray(user_indices, dtype=np.int64).ravel()
    i_idx = np.asarray(item_indices, dtype=np.int64).ravel()
    r_arr = np.asarray(ratings, dtype=np.float64).ravel()
    if not (u_idx.size == i_idx.size == r_arr.size) or u_idx.size == 0:
        raise ValueError("user_indices, item_indices, and ratings must be non-empty and equal length.")

    u_emb = np.asarray(user_embeddings, dtype=np.float64)[u_idx]
    i_emb = np.asarray(item_embeddings, dtype=np.float64)[i_idx]
    svd_dot = np.sum(u_emb * i_emb, axis=1, keepdims=True)
    u_norm = np.linalg.norm(u_emb, axis=1, keepdims=True)
    i_norm = np.linalg.norm(i_emb, axis=1, keepdims=True)

    u_cnt = np.asarray(user_train_counts, dtype=np.float64)[u_idx]
    i_cnt = np.asarray(item_train_counts, dtype=np.float64)[i_idx]
    cold_mask = (u_cnt <= cold_start_max_interactions) | (i_cnt <= cold_start_max_interactions)

    # Zero out unreliable CF embeddings for strict cold-start interactions if not already zero
    activity_feats = np.column_stack([
        np.log1p(np.maximum(u_cnt, 0.0)),
        np.log1p(np.maximum(i_cnt, 0.0)),
        cold_mask.astype(np.float64),
    ])

    blocks = [svd_dot, u_norm, i_norm, u_emb, i_emb, activity_feats]
    feature_names = (
        ["svd_dot", "user_emb_norm", "item_emb_norm"]
        + [f"user_svd_{k}" for k in range(u_emb.shape[1])]
        + [f"item_svd_{k}" for k in range(i_emb.shape[1])]
        + ["log_user_train_count", "log_item_train_count", "is_cold_start"]
    )

    if user_cluster_labels is not None:
        c_lbl = np.asarray(user_cluster_labels, dtype=np.float64)[u_idx][:, None]
        blocks.append(c_lbl)
        feature_names.append("user_cluster_id")

    if bicluster_scores is not None:
        bc = np.asarray(bicluster_scores, dtype=np.float64).ravel()[:, None]
        if bc.shape[0] != u_idx.size:
            raise ValueError("bicluster_scores length must match sample count.")
        blocks.append(bc)
        feature_names.append("bicluster_affinity")

    if item_side_features is not None:
        side = np.asarray(item_side_features, dtype=np.float64)[i_idx]
        if side.ndim == 1:
            side = side[:, None]
        blocks.append(side)
        feature_names.extend([f"side_feat_{k}" for k in range(side.shape[1])])

    X_hybrid = np.hstack(blocks).astype(np.float64)
    y_binary = (r_arr >= positive_threshold).astype(np.int32)

    return {
        "X": X_hybrid,
        "y": y_binary,
        "cold_start_mask": cold_mask,
        "feature_names": feature_names,
    }


def stratified_kfold_indices(
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic stratified K-Fold `(train_idx, val_idx)` splits (Classification I Slide 14)."""
    y_arr = (np.asarray(y).ravel() > 0).astype(np.int32)
    if n_splits < 2 or y_arr.size < n_splits:
        raise ValueError(f"Invalid n_splits={n_splits} for n_samples={y_arr.size}.")

    rng = np.random.default_rng(random_state)
    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    pos_folds = np.array_split(pos_idx, n_splits)
    neg_folds = np.array_split(neg_idx, n_splits)

    all_indices = np.arange(y_arr.size, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_idx = np.concatenate([pos_folds[k], neg_folds[k]])
        rng.shuffle(val_idx)
        train_mask = np.ones(y_arr.size, dtype=bool)
        train_mask[val_idx] = False
        train_idx = all_indices[train_mask]
        splits.append((train_idx, val_idx))
    return splits


# ==============================================================================
# 2. FEATURE SELECTION: FILTER (VARIANCE) & EMBEDDED (L1 LASSO) (Ch.2 Slides 15–30)
# ==============================================================================
class VarianceThresholdSelector:
    """Filter Feature Selection removing near-constant columns (Chapter 2 Slide 16)."""

    def __init__(self, threshold: float = 0.01) -> None:
        self.threshold = float(threshold)
        self.variances_: np.ndarray | None = None
        self.selected_indices_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "VarianceThresholdSelector":
        X_arr = np.asarray(X, dtype=np.float64)
        self.variances_ = np.var(X_arr, axis=0)
        keep = np.flatnonzero(self.variances_ > self.threshold)
        if keep.size == 0:
            # Fallback: retain the single feature with maximum variance (Slide 18)
            keep = np.array([int(np.argmax(self.variances_))], dtype=np.int64)
        self.selected_indices_ = keep.astype(np.int64)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.selected_indices_ is None:
            raise RuntimeError("Call fit(X) before transform(X).")
        return np.asarray(X, dtype=np.float64)[:, self.selected_indices_]

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class L1LassoSelector:
    """Embedded L1-Regularized Lasso Feature Selector via Proximal ISTA (Chapter 2 Slides 26–27).

    Minimizes: (1 / 2n) * ||X_std w + b - y||_2^2 + l1_lambda * ||w||_1.
    Soft-thresholding shrinks irrelevant/noisy feature coefficients to exact 0.0.
    """

    def __init__(
        self,
        l1_lambda: float = 0.05,
        max_iter: int = 400,
        tol: float = 1e-6,
    ) -> None:
        self.l1_lambda = float(l1_lambda)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.selected_indices_: np.ndarray | None = None

    @staticmethod
    def _soft_threshold(z: np.ndarray, thresh: float) -> np.ndarray:
        return np.sign(z) * np.maximum(np.abs(z) - thresh, 0.0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "L1LassoSelector":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_arr.shape

        self.mean_ = X_arr.mean(axis=0)
        scale = X_arr.std(axis=0)
        scale[scale <= 1e-12] = 1.0
        self.scale_ = scale

        Xs = (X_arr - self.mean_) / self.scale_
        self.intercept_ = float(y_arr.mean())
        yc = y_arr - self.intercept_

        # Lipschitz constant L of grad (1/2n)||Xs w - yc||^2 is largest eigenvalue of (Xs^T Xs)/n
        s_max = float(np.linalg.norm(Xs, ord=2))
        L = max((s_max * s_max) / max(n, 1), 1e-6)
        step = 1.0 / L

        w = np.zeros(d, dtype=np.float64)
        for _ in range(self.max_iter):
            grad = (Xs.T @ (Xs @ w - yc)) / float(n)
            w_next = self._soft_threshold(w - step * grad, step * self.l1_lambda)
            if float(np.max(np.abs(w_next - w))) <= self.tol:
                w = w_next
                break
            w = w_next

        self.coef_ = w
        keep = np.flatnonzero(np.abs(w) > 1e-6)
        if keep.size == 0:
            keep = np.array([int(np.argmax(np.abs(Xs.T @ yc)))], dtype=np.int64)
        self.selected_indices_ = keep.astype(np.int64)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.selected_indices_ is None:
            raise RuntimeError("Call fit(X, y) before transform(X).")
        return np.asarray(X, dtype=np.float64)[:, self.selected_indices_]

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)


# ==============================================================================
# 3. SUPERVISED CLASSIFIERS I: k-NN & KERNEL SVM (Classification I Slides 17–52)
# ==============================================================================
class KNNClassifierScratch:
    """Standardized k-Nearest Neighbors Binary Classifier (Classification I Slides 17–19 & Lab I)."""

    def __init__(self, k: int = 11, standardize: bool = True) -> None:
        self.k = max(1, int(k))
        self.standardize = bool(standardize)
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _scale(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if not self.standardize:
            return X_arr
        if fit:
            self.mean_ = X_arr.mean(axis=0)
            sc = X_arr.std(axis=0)
            sc[sc <= 1e-12] = 1.0
            self.scale_ = sc
        assert self.mean_ is not None and self.scale_ is not None
        return (X_arr - self.mean_) / self.scale_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifierScratch":
        self.X_train_ = self._scale(X, fit=True)
        self.y_train_ = (np.asarray(y).ravel() > 0).astype(np.int32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return positive-class vote fraction P(y = 1 | x) among k nearest neighbors."""
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Call fit(X, y) before predict_proba(X).")
        Xq = self._scale(X, fit=False)
        dists = cdist(Xq, self.X_train_, metric="euclidean")
        k_eff = min(self.k, self.X_train_.shape[0])
        nn_idx = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
        return np.mean(self.y_train_[nn_idx], axis=1).astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(np.int32)


class KernelSVMClassifier:
    """Soft-Margin Dual SVM with Linear, Polynomial, and Gaussian RBF Kernels (Slides 31–52).

    Solves the exact Dual Quadratic Program on Slide 47 & 50 via SMO (Sequential Minimal Optimization):
      max_alpha  sum_i alpha_i - 0.5 * sum_{i,j} alpha_i alpha_j y_i y_j K(x_i, x_j)
      subject to 0 <= alpha_i <= C  and  sum_i alpha_i y_i = 0,  with y_i in {-1, +1}.
    """

    def __init__(
        self,
        kernel: Literal["linear", "poly", "rbf"] = "rbf",
        C: float = 1.0,
        degree: int = 2,
        gamma: float | Literal["scale"] = "scale",
        max_passes: int = 30,
        max_epochs: int = 250,
        tol: float = 1e-3,
        standardize: bool = True,
        random_state: int = 42,
    ) -> None:
        self.kernel = kernel
        self.C = float(C)
        self.degree = int(degree)
        self.gamma = gamma
        self.max_passes = int(max_passes)
        self.max_epochs = int(max_epochs)
        self.tol = float(tol)
        self.standardize = bool(standardize)
        self.random_state = int(random_state)

        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.gamma_val_: float = 0.1
        self.alpha_: np.ndarray | None = None
        self.b_: float = 0.0
        self.support_Indices_: np.ndarray | None = None
        self.support_vectors_: np.ndarray | None = None
        self.support_alpha_y_: np.ndarray | None = None

    def _preprocess(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if not self.standardize:
            return X_arr
        if fit:
            self.mean_ = X_arr.mean(axis=0)
            sc = X_arr.std(axis=0)
            sc[sc <= 1e-12] = 1.0
            self.scale_ = sc
        assert self.mean_ is not None and self.scale_ is not None
        return (X_arr - self.mean_) / self.scale_

    def _compute_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Slide 51 exact kernel equations: Linear, Polynomial (xy^T + 1)^d, Gaussian RBF."""
        if self.kernel == "linear":
            return A @ B.T
        if self.kernel == "poly":
            return (A @ B.T + 1.0) ** self.degree
        if self.kernel == "rbf":
            sq_dists = cdist(A, B, metric="sqeuclidean")
            return np.exp(-self.gamma_val_ * sq_dists)
        raise ValueError(f"Unsupported kernel: {self.kernel}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelSVMClassifier":
        Xs = self._preprocess(X, fit=True)
        n, d = Xs.shape
        y_pm = np.where(np.asarray(y).ravel() > 0, 1.0, -1.0)

        if self.gamma == "scale":
            var_x = float(np.var(Xs))
            self.gamma_val_ = 1.0 / max(d * var_x, 1e-8)
        else:
            self.gamma_val_ = float(self.gamma)

        K = self._compute_kernel(Xs, Xs)
        alpha = np.zeros(n, dtype=np.float64)
        b = 0.0
        rng = np.random.default_rng(self.random_state)

        passes = 0
        epochs = 0
        # Maintain cached decision outputs f = (alpha * y) @ K + b for O(n) inner updates
        f = np.zeros(n, dtype=np.float64)

        while passes < self.max_passes and epochs < self.max_epochs:
            num_changed = 0
            epochs += 1
            for i in range(n):
                E_i = f[i] - y_pm[i]
                r_i = y_pm[i] * E_i
                if (r_i < -self.tol and alpha[i] < self.C) or (r_i > self.tol and alpha[i] > 0.0):
                    j = int(rng.integers(0, n - 1))
                    if j >= i:
                        j += 1
                    E_j = f[j] - y_pm[j]

                    ai_old, aj_old = alpha[i], alpha[j]
                    if y_pm[i] != y_pm[j]:
                        L = max(0.0, aj_old - ai_old)
                        H = min(self.C, self.C + aj_old - ai_old)
                    else:
                        L = max(0.0, ai_old + aj_old - self.C)
                        H = min(self.C, ai_old + aj_old)
                    if H - L <= 1e-10:
                        continue

                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= -1e-12:
                        continue

                    aj_new = np.clip(aj_old - (y_pm[j] * (E_i - E_j)) / eta, L, H)
                    if abs(aj_new - aj_old) < 1e-7:
                        continue

                    ai_new = ai_old + y_pm[i] * y_pm[j] * (aj_old - aj_new)

                    b1 = b - E_i - y_pm[i] * (ai_new - ai_old) * K[i, i] - y_pm[j] * (aj_new - aj_old) * K[i, j]
                    b2 = b - E_j - y_pm[i] * (ai_new - ai_old) * K[i, j] - y_pm[j] * (aj_new - aj_old) * K[j, j]
                    if 0.0 < ai_new < self.C:
                        b_new = b1
                    elif 0.0 < aj_new < self.C:
                        b_new = b2
                    else:
                        b_new = 0.5 * (b1 + b2)

                    # Incremental O(n) update to cached f
                    f += (
                        y_pm[i] * (ai_new - ai_old) * K[i]
                        + y_pm[j] * (aj_new - aj_old) * K[j]
                        + (b_new - b)
                    )
                    alpha[i], alpha[j], b = ai_new, aj_new, float(b_new)
                    num_changed += 1

            passes = (passes + 1) if num_changed == 0 else 0

        sv_mask = alpha > 1e-6
        if not np.any(sv_mask):
            # Fallback if all alphas remained 0 on degenerate data
            sv_mask[0] = True
        self.alpha_ = alpha
        self.b_ = float(b)
        self.support_Indices_ = np.flatnonzero(sv_mask)
        self.support_vectors_ = Xs[sv_mask]
        self.support_alpha_y_ = alpha[sv_mask] * y_pm[sv_mask]
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute raw signed margin score sum_{j in SV} alpha_j y_j K(x_j, z) + b (Slide 44)."""
        if self.support_vectors_ is None or self.support_alpha_y_ is None:
            raise RuntimeError("Call fit(X, y) before decision_function(X).")
        Xs = self._preprocess(X, fit=False)
        K_eval = self._compute_kernel(self.support_vectors_, Xs)
        return (self.support_alpha_y_ @ K_eval + self.b_).astype(np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return monotonic sigmoid-mapped probability score in (0, 1) suitable for ROC-AUC & threshold 0.5."""
        margins = np.clip(self.decision_function(X), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-margins))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0.0).astype(np.int32)


# ==============================================================================
# 4. DECISION TREE, ENSEMBLE LAW & RANDOM FOREST (Classification II Slides 2–24)
# ==============================================================================
def compute_binomial_ensemble_error(n_classifiers: int = 25, base_error: float = 0.35) -> float:
    """Compute exact majority-vote error rate of independent classifiers (Classification II Slide 4).

    Formula: e_ensemble = sum_{i = floor(K/2) + 1}^{K} C(K, i) * e^i * (1 - e)^(K - i).
    For K = 25, e = 0.35 -> 0.06044... (~0.06 on Slide 4).
    """
    K = int(n_classifiers)
    e = float(base_error)
    majority = K // 2 + 1
    return float(
        sum(math.comb(K, i) * (e ** i) * ((1.0 - e) ** (K - i)) for i in range(majority, K + 1))
    )


def compute_entropy_bits(y: np.ndarray) -> float:
    """Compute Shannon Entropy E = sum_{c=1..C} -(n_c / n) * log2(n_c / n) in bits (Slide 16)."""
    y_arr = np.asarray(y).ravel()
    n = y_arr.size
    if n == 0:
        return 0.0
    _, counts = np.unique(y_arr, return_counts=True)
    probs = counts[counts > 0].astype(np.float64) / float(n)
    return float(-np.sum(probs * np.log2(probs)))


def compute_gini(y: np.ndarray) -> float:
    """Compute Gini Impurity 1 - sum_{c=1..C} (n_c / n)^2 (Slide 15 & Ch.2 Slide 29)."""
    y_arr = np.asarray(y).ravel()
    n = y_arr.size
    if n == 0:
        return 0.0
    _, counts = np.unique(y_arr, return_counts=True)
    probs = counts.astype(np.float64) / float(n)
    return float(1.0 - np.sum(probs * probs))


def compute_information_gain(y_parent: np.ndarray, children: list[np.ndarray]) -> float:
    """Compute exact Information Gain I_r = E_0 - sum_i (n_i / n) * E_i (Classification II Slide 16)."""
    n = y_parent.size
    if n == 0:
        return 0.0
    e0 = compute_entropy_bits(y_parent)
    weighted_children = sum((child.size / float(n)) * compute_entropy_bits(child) for child in children if child.size > 0)
    return float(e0 - weighted_children)


@dataclass
class _TreeNode:
    prob_pos: float
    feature_idx: int = -1
    threshold: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None


class DecisionTreeClassifierScratch:
    """Binary Decision Tree supporting Entropy (Information Gain) & Gini splits (Classification II Slides 9–22)."""

    def __init__(
        self,
        criterion: Literal["entropy", "gini"] = "entropy",
        max_depth: int | None = 10,
        min_samples_split: int = 2,
        max_features: int | Literal["sqrt"] | None = None,
        max_thresholds: int = 32,
        random_state: int = 42,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = max(2, int(min_samples_split))
        self.max_features = max_features
        self.max_thresholds = max(2, int(max_thresholds))
        self.random_state = int(random_state)

        self.root_: _TreeNode | None = None
        self.feature_importances_: np.ndarray | None = None
        self._n_total: int = 1

    @staticmethod
    def _impurity_from_counts(n_pos: np.ndarray | float, n_tot: np.ndarray | float, criterion: str) -> np.ndarray | float:
        p1 = np.asarray(n_pos, dtype=np.float64) / np.maximum(np.asarray(n_tot, dtype=np.float64), 1e-12)
        p0 = 1.0 - p1
        if criterion == "gini":
            return 1.0 - (p1 * p1 + p0 * p0)
        # Entropy in base-2 bits
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(p1 > 1e-15, -p1 * np.log2(np.maximum(p1, 1e-15)), 0.0)
            t0 = np.where(p0 > 1e-15, -p0 * np.log2(np.maximum(p0, 1e-15)), 0.0)
        return t1 + t0

    def _resolve_m_features(self, d: int) -> int:
        if self.max_features is None:
            return d
        if self.max_features == "sqrt":
            return max(1, int(math.sqrt(d)))
        return max(1, min(d, int(self.max_features)))

    def _build(
        self,
        X: np.ndarray,
        y: np.ndarray,
        depth: int,
        rng: np.random.Generator,
        imp_acc: np.ndarray,
    ) -> _TreeNode:
        n, d = X.shape
        n_pos = int(np.sum(y))
        prob = float(n_pos / n)
        node = _TreeNode(prob_pos=prob)

        # Pure leaf (E = 0, Slide 17 Case 3) or stopping criteria reached
        if (
            n_pos == 0
            or n_pos == n
            or n < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node

        parent_imp = float(self._impurity_from_counts(n_pos, n, self.criterion))
        m_try = self._resolve_m_features(d)
        feat_candidates = (
            np.arange(d, dtype=np.int64)
            if m_try == d
            else rng.choice(d, size=m_try, replace=False)
        )

        best_gain = 1e-12
        best_feat = -1
        best_thresh = 0.0

        for f_idx in feat_candidates:
            col = X[:, f_idx]
            c_min, c_max = float(col.min()), float(col.max())
            if c_max - c_min <= 1e-12:
                continue

            uniq = np.unique(col)
            if uniq.size <= 1:
                continue
            midpoints = 0.5 * (uniq[:-1] + uniq[1:])
            if midpoints.size > self.max_thresholds:
                q_idx = np.linspace(0, midpoints.size - 1, self.max_thresholds, dtype=np.int64)
                midpoints = midpoints[q_idx]

            # Vectorized split evaluation across candidate thresholds
            left_mask = col[:, None] <= midpoints[None, :]
            n_left = np.sum(left_mask, axis=0).astype(np.float64)
            n_right = float(n) - n_left
            valid = (n_left >= 1.0) & (n_right >= 1.0)
            if not np.any(valid):
                continue

            left_mask = left_mask[:, valid]
            mid_valid = midpoints[valid]
            n_left = n_left[valid]
            n_right = n_right[valid]

            pos_left = np.sum(left_mask * y[:, None], axis=0).astype(np.float64)
            pos_right = float(n_pos) - pos_left

            imp_left = np.asarray(self._impurity_from_counts(pos_left, n_left, self.criterion))
            imp_right = np.asarray(self._impurity_from_counts(pos_right, n_right, self.criterion))
            gains = parent_imp - (n_left / n) * imp_left - (n_right / n) * imp_right

            loc_best = int(np.argmax(gains))
            if float(gains[loc_best]) > best_gain:
                best_gain = float(gains[loc_best])
                best_feat = int(f_idx)
                best_thresh = float(mid_valid[loc_best])

        if best_feat < 0:
            return node

        # Record sample-weighted impurity decrease (Chapter 2 Slide 29)
        imp_acc[best_feat] += (n / float(self._n_total)) * best_gain

        go_left = X[:, best_feat] <= best_thresh
        node.feature_idx = best_feat
        node.threshold = best_thresh
        node.left = self._build(X[go_left], y[go_left], depth + 1, rng, imp_acc)
        node.right = self._build(X[~go_left], y[~go_left], depth + 1, rng, imp_acc)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifierScratch":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = (np.asarray(y).ravel() > 0).astype(np.int32)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.size or y_arr.size == 0:
            raise ValueError("Invalid X or y dimensions for DecisionTreeClassifierScratch.")

        self._n_total = X_arr.shape[0]
        imp_acc = np.zeros(X_arr.shape[1], dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.root_ = self._build(X_arr, y_arr, 0, rng, imp_acc)

        tot_imp = float(imp_acc.sum())
        self.feature_importances_ = imp_acc / tot_imp if tot_imp > 1e-15 else imp_acc
        return self

    def _predict_one_prob(self, x_row: np.ndarray) -> float:
        curr = self.root_
        while curr is not None and curr.feature_idx >= 0:
            curr = curr.left if x_row[curr.feature_idx] <= curr.threshold else curr.right
        return curr.prob_pos if curr is not None else 0.5

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.root_ is None:
            raise RuntimeError("Call fit(X, y) before predict_proba(X).")
        X_arr = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_one_prob(row) for row in X_arr], dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(np.int32)


class RandomForestClassifierScratch:
    """Random Forest Ensemble of K Bootstrap Decision Trees (Classification II Slides 12–13 & Lab II K=100).

    3-Step Lecture Algorithm (Slide 12):
      1. Create K bootstrap sets X_1..X_K by drawing n objects with replacement (Slide 13).
      2. Learn an un-pruned (or deep) decision tree on each bootstrap set, randomly selecting m < d
         candidate features (`max_features="sqrt"`) at each internal split node.
      3. Aggregate predictions across all K trees via Majority Vote / Average probability response.
    Complexity (Slide 24): Theta(K * d * n log n).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        criterion: Literal["entropy", "gini"] = "entropy",
        max_depth: int | None = 10,
        min_samples_split: int = 2,
        max_features: int | Literal["sqrt"] | None = "sqrt",
        random_state: int = 42,
    ) -> None:
        self.n_estimators = max(1, int(n_estimators))
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.random_state = int(random_state)

        self.trees_: list[DecisionTreeClassifierScratch] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifierScratch":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = (np.asarray(y).ravel() > 0).astype(np.int32)
        n, d = X_arr.shape

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        imp_sum = np.zeros(d, dtype=np.float64)

        for k in range(self.n_estimators):
            # Step 1 (Slide 13): Bootstrap sample of size n drawn WITH replacement
            boot_idx = rng.integers(0, n, size=n)
            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeClassifierScratch(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=tree_seed,
            ).fit(X_arr[boot_idx], y_arr[boot_idx])
            self.trees_.append(tree)
            if tree.feature_importances_ is not None:
                imp_sum += tree.feature_importances_

        tot = float(imp_sum.sum())
        self.feature_importances_ = imp_sum / tot if tot > 1e-15 else imp_sum
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average positive-class response across all K trees (Slide 12 Step 3)."""
        if not self.trees_:
            raise RuntimeError("Call fit(X, y) before predict_proba(X).")
        X_arr = np.asarray(X, dtype=np.float64)
        all_probs = np.column_stack([tree.predict_proba(X_arr) for tree in self.trees_])
        return np.mean(all_probs, axis=1).astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Majority vote across all K trees in the forest (Slide 23 & Lab II)."""
        if not self.trees_:
            raise RuntimeError("Call fit(X, y) before predict(X).")
        X_arr = np.asarray(X, dtype=np.float64)
        votes = np.column_stack([tree.predict(X_arr) for tree in self.trees_])
        return (np.mean(votes, axis=1) >= 0.5).astype(np.int32)


def run_hybrid_classification_pipeline(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for WBS-26..30 full Amazon 10-core Hybrid Cold-Start experiments."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"WBS-05 Hybrid Feature Fusion, Selectors (Variance/Lasso/RF) & Classifiers (KNN, SVM, DT, RF) ready! "
        f"TODO (Thế Anh - WBS-26..30): Run 5-Fold CV & Cold-Start ROC-AUC with RF K={config['hybrid_classification']['random_forest_n_estimators']}."
    )
