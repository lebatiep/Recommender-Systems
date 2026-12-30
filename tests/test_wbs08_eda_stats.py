"""Automated Mathematical & Figure Verification Tests for WBS-08 (Statistical EDA).

Verifies every formula from Dr. Nhat-Quang Doan's `Statistics and Dimensionality Reduction` (Slides 8–16):
1. Population (`1 / n`, Slide 8–9) vs. Sample (`1 / (n - 1)`, Slide 9–10) Variance & Covariance,
   plus `cov(x, x) == var(x)` and symmetry `C == C^T` (Slides 11–12).
2. Exact Sample Covariance Matrix on Dr. Doan's Slide 28 4x3 worked matrix:
   `X = [[7, 4, 3], [4, 1, 8], [6, 3, 5], [8, 6, 1]]`.
3. Pearson Correlation Matrix `cor(x, y) = cov(x, y) / (sigma_x * sigma_y)` (Slide 16):
   - Unit diagonal, bounds in `[-1, 1]`, positive affine scale-invariance, and zero linear correlation
     on symmetric parabola `y = x^2` (Slide 16 bottom visual example).
4. Long-Tail Pareto & Gini metrics and live validation of generated `.png` figures and `.ipynb` notebook.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import get_project_root, load_config
from src.eda_stats import (
    compute_correlation_matrix,
    compute_covariance_matrix,
    compute_descriptive_stats,
    compute_long_tail_metrics,
)


def test_mean_variance_and_slide28_covariance_matrix() -> None:
    # Exact 4x3 matrix from Dr. Doan's Slide 28
    X = np.array([
        [7.0, 4.0, 3.0],
        [4.0, 1.0, 8.0],
        [6.0, 3.0, 5.0],
        [8.0, 6.0, 1.0],
    ])
    stats_col0 = compute_descriptive_stats(X[:, 0])
    # Mean of [7, 4, 6, 8] = 6.25; squared diffs = [0.5625, 5.0625, 0.0625, 3.0625] -> sum = 8.75
    assert math.isclose(stats_col0["mean"], 6.25, abs_tol=1e-9)
    assert math.isclose(stats_col0["pop_variance"], 8.75 / 4.0, abs_tol=1e-9)     # Slide 8: / n
    assert math.isclose(stats_col0["sample_variance"], 8.75 / 3.0, abs_tol=1e-9)  # Slide 10: / (n - 1)

    C_sample = compute_covariance_matrix(X, ddof=1)
    C_pop = compute_covariance_matrix(X, ddof=0)
    assert np.allclose(C_sample, C_sample.T)
    assert np.allclose(C_sample * 3.0, C_pop * 4.0)
    assert math.isclose(C_sample[0, 0], stats_col0["sample_variance"], abs_tol=1e-9)
    # Col 0 and Col 1 move in lockstep (col1 = col0 - 3 except row 4: [7,4], [4,1], [6,3], [8,6]) -> cov > 0
    # Col 0 and Col 2 move oppositely -> anti-correlated cov < 0 (Slide 11!)
    assert C_sample[0, 1] > 0.0
    assert C_sample[0, 2] < 0.0
    # Covariance matrix must be Positive Semi-Definite (eigenvalues >= 0)
    eigvals = np.linalg.eigvalsh(C_sample)
    assert float(eigvals.min()) >= -1e-12


def test_pearson_correlation_scale_invariance_and_nonlinear_zero() -> None:
    x = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    y_linear_pos = 2.5 * x + 10.0
    y_linear_neg = -4.0 * x - 7.0
    y_parabola = x * x  # Symmetric non-linear relationship -> cor(x, y) == 0.0 (Slide 16 bottom row!)

    X = np.column_stack([x, y_linear_pos, y_linear_neg, y_parabola])
    R = compute_correlation_matrix(X)

    assert np.allclose(np.diag(R), 1.0)
    assert math.isclose(R[0, 1], 1.0, abs_tol=1e-9)
    assert math.isclose(R[0, 2], -1.0, abs_tol=1e-9)
    assert math.isclose(R[0, 3], 0.0, abs_tol=1e-9)


def test_long_tail_metrics_and_live_eda_artifacts() -> None:
    # Extreme Pareto array: 1 blockbuster with 81 interactions + 9 tail items with 1 interaction = 90 total
    degs = np.array([81] + [1] * 9, dtype=np.int64)
    lt = compute_long_tail_metrics(degs)
    assert math.isclose(lt["top_10pct_interaction_share"], 81.0 / 90.0, abs_tol=1e-9)
    assert lt["mean_to_median_ratio"] > 8.0
    assert lt["gini_concentration"] > 0.70

    # Live artifact verification when pipeline has executed
    cfg = load_config()
    root = get_project_root()
    fig_dir = root / cfg["paths"]["figures_dir"]
    summary_json = root / cfg["paths"]["metrics_dir"] / "wbs08_eda_summary.json"
    nb_path = root / "notebooks" / "01_eda_stats.ipynb"

    if summary_json.exists():
        data = json.loads(summary_json.read_text(encoding="utf-8"))
        assert 70.0 < data["amazon_10core_positive_class_pct"] < 85.0
        for fig_name in (
            "wbs08_rating_distribution_comparison.png",
            "wbs08_long_tail_powerlaw.png",
            "wbs08_covariance_correlation_heatmap.png",
        ):
            fp = fig_dir / fig_name
            assert fp.exists() and fp.stat().st_size > 15_000, f"Missing or empty figure: {fp}"

    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 6


if __name__ == "__main__":
    test_mean_variance_and_slide28_covariance_matrix()
    test_pearson_correlation_scale_invariance_and_nonlinear_zero()
    test_long_tail_metrics_and_live_eda_artifacts()
    print("[OK] All WBS-08 Statistical EDA, Covariance/Correlation & Long-Tail tests passed!")
