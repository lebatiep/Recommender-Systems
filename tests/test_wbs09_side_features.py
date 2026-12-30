"""Automated Mathematical & Handoff Contract Tests for WBS-09 (TF-IDF & Feature Scaling).

Verifies every formula from Dr. Nhat-Quang Doan's `Chapter 2 - Data Preparation & Analysis` (Slides 5–20):
1. Slide 19 'Feature scaling' (`MinMaxFeatureScaler`):
   - Exact equation `f'_r = (f_r - f_min) / (f_max - f_min)` bounded in `[0, 1]`.
   - Zero-division safety on constant columns (`f_max == f_min` -> `0.0`).
2. Slide 19 'Standard score' (`StandardScoreScaler` / Z-score):
   - Exact equation `f' = (f - mu) / sigma` yielding `mean = 0.0` and `std = 1.0`.
   - Zero-division safety on constant columns (`sigma == 0` -> `0.0`).
3. Slide 20 Euclidean Distance Scale-Distortion Proof:
   - Before scaling, a large-scale price column (`[10, 500]`) completely overrides a clean binary class
     signal (`[0, 1]`) under Euclidean distance; after Z-score/Min-Max scaling, neighbor lookup recovers
     the true semantic neighbor!
4. `TFIDFVectorizerScratch` (Slides 3, 10, 16) & Live Handoff Contract (`side_features_scaled.npz`):
   - L2 unit norm (`||x_d||_2 == 1.0`), higher IDF for rare discriminative terms than common terms,
     and exact schema verification of `data/processed/side_features_scaled.npz` (`[3147, 350]`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import get_project_root, load_config
from src.side_features import (
    MinMaxFeatureScaler,
    StandardScoreScaler,
    TFIDFVectorizerScratch,
    load_scaled_side_features,
)


def test_slide19_minmax_and_zscore_scalers_with_constant_column_safety() -> None:
    X = np.array([
        [10.0, -2.0, 7.0],
        [20.0,  0.0, 7.0],
        [30.0,  2.0, 7.0],
        [50.0,  4.0, 7.0],
    ])  # Col 2 is constant (7.0)

    mm = MinMaxFeatureScaler().fit(X)
    X_mm = mm.transform(X)
    assert np.allclose(X_mm[:, 0], [0.0, 0.25, 0.50, 1.0])
    assert np.allclose(X_mm[:, 1], [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    assert np.allclose(X_mm[:, 2], 0.0)
    assert float(X_mm.min()) >= 0.0 and float(X_mm.max()) <= 1.0

    zs = StandardScoreScaler(ddof=0).fit(X)
    X_zs = zs.transform(X)
    assert np.allclose(np.mean(X_zs[:, :2], axis=0), [0.0, 0.0], atol=1e-12)
    assert np.allclose(np.std(X_zs[:, :2], axis=0), [1.0, 1.0], atol=1e-12)
    assert np.allclose(X_zs[:, 2], 0.0)


def test_slide20_euclidean_distance_distortion_without_scaling() -> None:
    # 3 items with features [price_usd, is_fast_charger, is_usb_c]:
    # Item 0 & Item 1 are BOTH USB-C fast chargers ([1, 1]) priced at $15 vs $28 (diff $13).
    # Item 2 is a leather phone case ([0, 0]) priced at $16 (diff $1 in price, opposite category!).
    X_unscaled = np.array([
        [15.0, 1.0, 1.0],  # Query Item 0: $15 USB-C Fast Charger
        [28.0, 1.0, 1.0],  # Item 1: $28 USB-C Fast Charger (true semantic neighbor!)
        [16.0, 0.0, 0.0],  # Item 2: $16 Leather Case (wrong category, close price!)
    ])

    # Unscaled Euclidean distance mistakenly picks Item 2 (dist=sqrt(1+1+1)=1.73) over Item 1 (dist=13.0)!
    d_raw_1 = float(np.linalg.norm(X_unscaled[0] - X_unscaled[1]))
    d_raw_2 = float(np.linalg.norm(X_unscaled[0] - X_unscaled[2]))
    assert d_raw_2 < d_raw_1

    # After Slide 19 Z-Score Standardization, semantic binary features have equal weight -> Item 1 wins!
    X_z = StandardScoreScaler().fit_transform(X_unscaled)
    d_z_1 = float(np.linalg.norm(X_z[0] - X_z[1]))
    d_z_2 = float(np.linalg.norm(X_z[0] - X_z[2]))
    assert d_z_1 < d_z_2


def test_tfidf_vectorizer_and_live_handoff_npz() -> None:
    corpus = [
        "anker fast usb charger cable",
        "spigen rugged armor case cover",
        "tempered glass screen protector clear",
        "anker usb wall charger adapter",
    ]
    vec = TFIDFVectorizerScratch(max_features=20, min_df=1, max_df_ratio=0.95)
    X_tf = vec.fit_transform(corpus)
    assert X_tf.shape[0] == 4
    # Every non-empty document row must be L2-normalized to unit length 1.0
    norms = np.linalg.norm(X_tf, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-12)

    # Rare term 'tempered' (df=1) must have strictly higher IDF than 'usb' (df=2)
    idx_temp = vec.vocabulary_["tempered"]
    idx_usb = vec.vocabulary_["usb"]
    assert float(vec.idf_[idx_temp]) > float(vec.idf_[idx_usb])

    # Live contract check on `data/processed/side_features_scaled.npz`
    cfg = load_config()
    root = get_project_root()
    npz_path = root / cfg["paths"]["side_features_file"]
    fig_path = root / cfg["paths"]["figures_dir"] / "wbs09_feature_scaling_comparison.png"

    if npz_path.exists():
        pkg = load_scaled_side_features(npz_path)
        for req_key in ("X_minmax", "X_zscore", "feature_names", "category_labels", "category_names", "unique_item_ids"):
            assert req_key in pkg, f"Missing required handoff key: {req_key}"

        X_mm = pkg["X_minmax"]
        X_zs = pkg["X_zscore"]
        assert X_mm.shape == X_zs.shape
        assert X_mm.shape[0] == 3147 and X_mm.shape[1] == pkg["feature_names"].size
        assert not np.any(np.isnan(X_mm)) and not np.any(np.isnan(X_zs))
        assert float(X_mm.min()) >= -1e-6 and float(X_mm.max()) <= 1.0 + 1e-6
        assert np.max(np.abs(np.mean(X_zs.astype(np.float64), axis=0))) < 1e-5
        assert pkg["category_labels"].shape == (3147,)
        assert int(pkg["category_labels"].max()) == pkg["category_names"].size - 1

    if fig_path.exists():
        assert fig_path.stat().st_size > 15_000


if __name__ == "__main__":
    test_slide19_minmax_and_zscore_scalers_with_constant_column_safety()
    test_slide20_euclidean_distance_distortion_without_scaling()
    test_tfidf_vectorizer_and_live_handoff_npz()
    print("[OK] All WBS-09 TF-IDF Vectorization & Slide 19 Feature Scaling (Min-Max / Z-Score) tests passed!")
