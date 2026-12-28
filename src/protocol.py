"""Shared Experimental Protocol & Evaluation Metrics (WBS-01 — Leader Tiệp).

Implements every evaluation criterion required across Dr. Nhat-Quang Doan's ML2 lectures:
1. Rating Prediction Metrics: RMSE, MAE (clipped to rating scale [1, 5]).
2. Clustering Validation (Slides 43–50 of Data Mining - Clustering):
   - Internal: Quantization Error (Intra-class distance), Davies-Bouldin Index, Dunn Index.
   - External: Clustering Accuracy (Purity), Mutual Information (MI, log2),
               Normalized Mutual Information (NMI), Rand Index, Jaccard Index.
3. Binary Classification Validation (Slides 53–55 of Classification I):
   - Confusion Matrix (TP, FP, FN, TN), Accuracy, Error Rate, Precision, Recall, ROC-AUC.
4. High-resolution Wall-Clock Timer (`RuntimeTimer`) & Standardized CSV Benchmark Logger
   aligned directly with Tab `4_ThucNghiem_Metrics` on the team's Google Sheet.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

from .config_loader import get_project_root


@dataclass
class RuntimeTimer:
    """Context manager measuring exact wall-clock execution time via time.perf_counter()."""

    elapsed_sec: float = 0.0
    _start: float = 0.0

    def __enter__(self) -> "RuntimeTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.elapsed_sec = time.perf_counter() - self._start


# ==============================================================================
# 1. RATING PREDICTION METRICS (Memory-CF, SVD-CF, Cluster-CF, Co-Clustering CF)
# ==============================================================================
def evaluate_rating_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rating_scale: tuple[float, float] = (1.0, 5.0),
) -> dict[str, float]:
    """Compute RMSE and MAE after clipping predictions to the valid rating range."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Mismatched or empty rating arrays: {yt.shape} vs {yp.shape}")

    yp_clipped = np.clip(yp, rating_scale[0], rating_scale[1])
    diff = yt - yp_clipped
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    return {"rmse": rmse, "mae": mae}


# ==============================================================================
# 2. CLUSTERING INTERNAL & EXTERNAL METRICS (Slides 43–50, Clustering Lecture)
# ==============================================================================
def evaluate_clustering(
    X: np.ndarray | None,
    cluster_labels: np.ndarray,
    true_labels: np.ndarray | None = None,
    ignore_noise_label: int = -1,
) -> dict[str, float | None]:
    """Compute Internal (QE, Davies-Bouldin, Dunn) and External (Acc, MI, NMI, Rand, Jaccard) metrics.

    Matches the exact mathematical definitions in Dr. Nhat-Quang Doan's Clustering slides (pp. 43–50).
    """
    c_all = np.asarray(cluster_labels).ravel()
    if c_all.size == 0:
        raise ValueError("cluster_labels cannot be empty.")

    # Filter out DBSCAN noise points (-1) for centroid-based internal geometry metrics
    valid_mask = c_all != ignore_noise_label
    results: dict[str, float | None] = {
        "quantization_error": None,
        "davies_bouldin": None,
        "dunn_index": None,
        "clustering_accuracy": None,
        "mutual_information": None,
        "nmi": None,
        "rand_index": None,
        "jaccard_index": None,
        "noise_ratio": float(np.mean(~valid_mask)),
    }

    if X is not None:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.shape[0] != c_all.size:
            raise ValueError("Row count of X must match length of cluster_labels.")

        X_valid = X_arr[valid_mask]
        c_valid = c_all[valid_mask]
        unique_clusters = np.unique(c_valid)
        K = unique_clusters.size

        if K >= 2 and X_valid.shape[0] > K:
            centroids = np.zeros((K, X_valid.shape[1]), dtype=np.float64)
            mu = np.zeros(K, dtype=np.float64)       # Mean distance to centroid (Slide 44)
            diam = np.zeros(K, dtype=np.float64)     # Intra-cluster diameter estimate Delta(l)
            qe_total = 0.0

            for idx, cid in enumerate(unique_clusters):
                pts = X_valid[c_valid == cid]
                w_k = pts.mean(axis=0)
                centroids[idx] = w_k
                dists = np.linalg.norm(pts - w_k, axis=1)
                qe_total += float(dists.sum())
                mu[idx] = float(dists.mean()) if dists.size > 0 else 0.0
                if pts.shape[0] <= 500:
                    pw = cdist(pts, pts, metric="euclidean")
                    diam[idx] = float(pw.max()) if pw.size > 0 else 0.0
                else:
                    # Tight O(n_k * d) diameter bound for large clusters
                    diam[idx] = float(2.0 * dists.max())

            centroid_dists = cdist(centroids, centroids, metric="euclidean")
            np.fill_diagonal(centroid_dists, np.inf)

            # Davies-Bouldin Index: (1/K) * sum_i max_{j != i} (mu_i + mu_j) / d(w_i, w_j)
            db_terms = np.max((mu[:, None] + mu[None, :]) / centroid_dists, axis=1)
            results["quantization_error"] = qe_total
            results["davies_bouldin"] = float(np.mean(db_terms))

            # Dunn Index (Slide 44): min_{i != j} d(w_i, w_j) / max_l Delta(l)
            max_diam = float(np.max(diam))
            if max_diam > 0.0:
                results["dunn_index"] = float(np.min(centroid_dists) / max_diam)

    if true_labels is not None:
        y_all = np.asarray(true_labels).ravel()
        if y_all.size != c_all.size:
            raise ValueError("true_labels and cluster_labels must have identical length.")

        N = c_all.size
        b_vals, b_inv = np.unique(y_all, return_inverse=True)
        c_vals, c_inv = np.unique(c_all, return_inverse=True)
        L, K_ext = b_vals.size, c_vals.size

        # Contingency Matrix n_{l, k} (Slide 45): rows = true classes B_l, cols = clusters C_k
        contingency = np.zeros((L, K_ext), dtype=np.int64)
        np.add.at(contingency, (b_inv, c_inv), 1)

        # 1. Clustering Accuracy / Purity (Slide 46 & 49): (1/N) * sum_{k=1..K} max_{l} n_{l,k}
        acc = float(np.sum(np.max(contingency, axis=0)) / N)

        # 2. Mutual Information & NMI using base-2 logarithm (Slide 46 & 49–51)
        n_B = contingency.sum(axis=1).astype(np.float64)
        n_C = contingency.sum(axis=0).astype(np.float64)
        nz_l, nz_k = np.nonzero(contingency)
        n_lk = contingency[nz_l, nz_k].astype(np.float64)

        # Note: standard normalized probability MI (bits) = sum (n_lk / N) * log2((N * n_lk) / (n_Bl * n_Ck))
        # Both unnormalized count-sum and probability-normalized cancel N cleanly in NMI!
        mi_bits = float(np.sum((n_lk / N) * np.log2((N * n_lk) / (n_B[nz_l] * n_C[nz_k]))))
        h_B = float(-np.sum((n_B[n_B > 0] / N) * np.log2(n_B[n_B > 0] / N)))
        h_C = float(-np.sum((n_C[n_C > 0] / N) * np.log2(n_C[n_C > 0] / N)))
        nmi = float(mi_bits / np.sqrt(h_B * h_C)) if (h_B > 0.0 and h_C > 0.0) else 0.0

        # 3. Pair-counting Rand Index & Jaccard Index in O(L * K) (Slide 47 & 50)
        total_pairs = N * (N - 1) // 2
        n11 = int(np.sum(contingency * (contingency - 1) // 2))
        same_B = int(np.sum(contingency.sum(axis=1) * (contingency.sum(axis=1) - 1) // 2))
        same_C = int(np.sum(contingency.sum(axis=0) * (contingency.sum(axis=0) - 1) // 2))
        n10 = same_B - n11
        n01 = same_C - n11
        n00 = total_pairs - n11 - n10 - n01

        rand_idx = float((n00 + n11) / total_pairs) if total_pairs > 0 else 1.0
        denom_jaccard = n11 + n10 + n01
        jaccard_idx = float(n11 / denom_jaccard) if denom_jaccard > 0 else 1.0

        results["clustering_accuracy"] = acc
        results["mutual_information"] = mi_bits
        results["nmi"] = nmi
        results["rand_index"] = rand_idx
        results["jaccard_index"] = jaccard_idx

    return results


# ==============================================================================
# 3. BINARY CLASSIFICATION METRICS (Slides 53–55, Classification I Lecture)
# ==============================================================================
def _roc_auc_score_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U / trapezoidal ROC-AUC computation with tie handling."""
    pos_mask = y_true == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(y_score.size, dtype=np.float64)

    i = 0
    n = y_score.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[pos_mask]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def evaluate_binary_classification(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute Confusion Matrix, Accuracy, Error Rate, Precision, Recall, and ROC-AUC."""
    yt = (np.asarray(y_true).ravel() > 0).astype(np.int32)
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    if yt.size != ys.size or yt.size == 0:
        raise ValueError("y_true and y_score must be non-empty and have matching length.")

    yp = (ys >= threshold).astype(np.int32)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    acc = float((tp + tn) / yt.size)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    auc = _roc_auc_score_numpy(yt, ys)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": acc,
        "error_rate": 1.0 - acc,
        "precision": precision,
        "recall": recall,
        "roc_auc": auc,
    }


# ==============================================================================
# 4. STANDARDIZED CSV BENCHMARK LOGGERS (Maps directly to Google Sheets Tab 4)
# ==============================================================================
def _append_csv_row(csv_path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def log_clustering_benchmark(
    algorithm: str,
    feature_space: str,
    best_params: str,
    metrics: dict[str, Any],
    runtime_sec: float,
    owner: str,
) -> Path:
    """Append a standardized row to results/metrics/table2_clustering.csv."""
    out = get_project_root() / "results" / "metrics" / "table2_clustering.csv"
    fields = [
        "algorithm",
        "feature_space",
        "best_params",
        "davies_bouldin",
        "dunn_index",
        "quantization_error",
        "nmi",
        "rand_index",
        "jaccard_index",
        "runtime_sec",
        "owner",
    ]
    row = {
        "algorithm": algorithm,
        "feature_space": feature_space,
        "best_params": best_params,
        "davies_bouldin": metrics.get("davies_bouldin"),
        "dunn_index": metrics.get("dunn_index"),
        "quantization_error": metrics.get("quantization_error"),
        "nmi": metrics.get("nmi"),
        "rand_index": metrics.get("rand_index"),
        "jaccard_index": metrics.get("jaccard_index"),
        "runtime_sec": round(runtime_sec, 4),
        "owner": owner,
    }
    _append_csv_row(out, fields, row)
    return out


def log_model_benchmark(
    family: str,
    model_name: str,
    theoretical_complexity: str,
    fit_time_sec: float,
    predict_time_sec: float,
    owner: str,
    rating_metrics: dict[str, Any] | None = None,
    clf_metrics: dict[str, Any] | None = None,
) -> Path:
    """Append a standardized row to results/metrics/table3_models.csv."""
    out = get_project_root() / "results" / "metrics" / "table3_models.csv"
    fields = [
        "family",
        "model_name",
        "rmse",
        "mae",
        "accuracy",
        "precision",
        "recall",
        "roc_auc",
        "theoretical_complexity",
        "fit_time_sec",
        "predict_time_sec",
        "owner",
    ]
    rm = rating_metrics or {}
    cm = clf_metrics or {}
    row = {
        "family": family,
        "model_name": model_name,
        "rmse": rm.get("rmse", ""),
        "mae": rm.get("mae", ""),
        "accuracy": cm.get("accuracy", ""),
        "precision": cm.get("precision", ""),
        "recall": cm.get("recall", ""),
        "roc_auc": cm.get("roc_auc", ""),
        "theoretical_complexity": theoretical_complexity,
        "fit_time_sec": round(fit_time_sec, 4),
        "predict_time_sec": round(predict_time_sec, 4),
        "owner": owner,
    }
    _append_csv_row(out, fields, row)
    return out
