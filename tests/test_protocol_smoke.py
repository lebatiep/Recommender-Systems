"""Automated Smoke & Mathematical Verification Test Suite (WBS-01 — Leader Tiệp).

Verifies:
1. `config.yaml` loads cleanly and locks `random_state = 42`.
2. `RuntimeTimer` accurately records elapsed wall-clock seconds.
3. `evaluate_rating_predictions` computes exact RMSE & MAE with [1, 5] clipping.
4. `evaluate_clustering` matches Dr. Nhat-Quang Doan's EXACT 10-object worked example
   from Slides 48–50 of `Data Mining - Clustering` (Acc = 0.9, Rand = 32/45, Jaccard = 10/23),
   as well as Internal validation metrics (Davies-Bouldin, Dunn Index, Quantization Error).
5. `evaluate_binary_classification` computes exact Confusion Matrix, Precision, Recall,
   Accuracy, Error Rate, and ROC-AUC.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Ensure repository root is importable when executed directly via `python tests/test_protocol_smoke.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config, set_global_seed
from src.protocol import (
    RuntimeTimer,
    evaluate_binary_classification,
    evaluate_clustering,
    evaluate_rating_predictions,
)


def test_config_and_seed_determinism() -> None:
    cfg = load_config()
    assert cfg["project"]["random_state"] == 42
    assert cfg["protocol"]["train_ratio"] == 0.80
    assert cfg["protocol"]["test_ratio"] == 0.20
    assert cfg["protocol"]["cv_folds"] == 5
    assert cfg["hybrid_classification"]["random_forest_n_estimators"] == 100

    set_global_seed(42)
    a = np.random.rand(5)
    set_global_seed(42)
    b = np.random.rand(5)
    assert np.allclose(a, b), "Global seed lock failed to reproduce identical NumPy draws!"


def test_rating_metrics() -> None:
    y_true = np.array([5.0, 4.0, 2.0, 1.0])
    y_pred = np.array([5.5, 3.0, 2.0, 0.5])  # clipped -> [5.0, 3.0, 2.0, 1.0] -> errors [0, 1, 0, 0]
    m = evaluate_rating_predictions(y_true, y_pred, rating_scale=(1.0, 5.0))
    assert math.isclose(m["rmse"], 0.5, rel_tol=1e-6)
    assert math.isclose(m["mae"], 0.25, rel_tol=1e-6)


def test_clustering_lecture_worked_example() -> None:
    """Verify External Clustering Metrics against Dr. Doan's worked example (Clustering Slides 48–50).

    Slide 48:
      True labels Y     = {1, 1, 1, 1, 2, 2, 2, 2, 2, 2}
      Cluster labels C  = {1, 1, 1, 2, 2, 2, 3, 3, 3, 3}
    Slide 49–50 expected exact values:
      Accuracy = (3 + 2 + 4) / 10 = 0.9
      N00 = 22, N11 = 10, N10 = 11, N01 = 2
      Rand Index    = (22 + 10) / 45 = 32 / 45
      Jaccard Index = 10 / (10 + 11 + 2) = 10 / 23
    """
    y_true = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    y_clust = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 3])

    # Create 3 well-separated 2D synthetic blobs for Internal metrics verification
    X_syn = np.array([
        [0.0, 0.0], [0.1, 0.0], [0.0, 0.1],
        [5.0, 5.0], [5.1, 5.0], [5.0, 5.1],
        [10.0, 0.0], [10.1, 0.0], [10.0, 0.1], [10.1, 0.1],
    ])

    metrics = evaluate_clustering(X_syn, y_clust, true_labels=y_true)
    assert math.isclose(metrics["clustering_accuracy"], 0.9, rel_tol=1e-6)
    assert math.isclose(metrics["rand_index"], 32.0 / 45.0, rel_tol=1e-6)
    assert math.isclose(metrics["jaccard_index"], 10.0 / 23.0, rel_tol=1e-6)
    assert metrics["nmi"] is not None and 0.0 < metrics["nmi"] <= 1.0
    assert metrics["davies_bouldin"] is not None and metrics["davies_bouldin"] < 0.2
    assert metrics["dunn_index"] is not None and metrics["dunn_index"] > 10.0
    assert metrics["quantization_error"] is not None and metrics["quantization_error"] > 0.0


def test_classification_and_timer() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_score = np.array([0.9, 0.8, 0.3, 0.1])
    with RuntimeTimer() as timer:
        clf = evaluate_binary_classification(y_true, y_score, threshold=0.5)
    assert timer.elapsed_sec >= 0.0
    assert clf["tp"] == 2 and clf["tn"] == 2 and clf["fp"] == 0 and clf["fn"] == 0
    assert math.isclose(clf["accuracy"], 1.0)
    assert math.isclose(clf["error_rate"], 0.0)
    assert math.isclose(clf["precision"], 1.0)
    assert math.isclose(clf["recall"], 1.0)
    assert math.isclose(clf["roc_auc"], 1.0)


if __name__ == "__main__":
    test_config_and_seed_determinism()
    test_rating_metrics()
    test_clustering_lecture_worked_example()
    test_classification_and_timer()
    print("[OK] All WBS-01 Experimental Protocol smoke & mathematical checks passed!")
