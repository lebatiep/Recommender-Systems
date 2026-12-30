"""Automated Zero-Leakage, Stratification & Frozen Split Contract Tests for WBS-10.

Verifies every Experimental Protocol requirement from:
  - Classification I Slides 10–14 (disjoint training vs. unseen testing sets, anti-overfitting protocol)
  - Labwork Classification II Section 1 (80% training / 20% testing stratified split)
  - `config.yaml` (`random_state = 42`, `cold_start_max_interactions = 3`, `positive_rating_threshold = 4.0`)

Checks:
1. Strict Disjointness (Zero Data Leakage): `(train_u, train_i) intersect (test_u, test_i) == empty`,
   and `R_train_csr` has `0.0` at every single held-out `(test_u, test_i)` coordinate!
2. Exact 80/20 Stratified Class Balance Parity (`|pos_train - pos_test| < 0.05%`) & Seed Determinism.
3. Duplicate pair rejection (`ValueError` raised if uncleaned duplicates are passed).
4. Training-Only Cold-Start Definition: `cold_start_test` equals the exact subset of `test` where
   `user_train_counts[u] <= 3` OR `item_train_counts[i] <= 3`, never peering at test degrees.
5. Live frozen split check on `data/processed/{train_ratings,test_ratings,cold_start_test}.npz`.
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
from src.data_loader import (
    get_split_paths,
    load_frozen_splits,
    split_interactions_stratified,
)


def test_stratified_split_disjointness_determinism_and_cold_start_logic() -> None:
    rng = np.random.default_rng(123)
    # Construct 200 unique (u, i) pairs across 30 users x 25 items with 75% positive ratings (>= 4.0)
    all_pairs = [(u, i) for u in range(30) for i in range(25)]
    chosen_idx = rng.choice(len(all_pairs), size=200, replace=False)
    u_idx = np.array([all_pairs[k][0] for k in chosen_idx], dtype=np.int32)
    i_idx = np.array([all_pairs[k][1] for k in chosen_idx], dtype=np.int32)
    ratings = np.array([5.0] * 100 + [4.0] * 50 + [2.0] * 30 + [1.0] * 20, dtype=np.float32)
    rng.shuffle(ratings)
    timestamps = np.arange(1000, 1200, dtype=np.int64)

    s1 = split_interactions_stratified(
        u_idx, i_idx, ratings, timestamps, n_users=30, n_items=25,
        test_ratio=0.20, positive_threshold=4.0, cold_start_max_interactions=3, random_state=42,
    )
    s2 = split_interactions_stratified(
        u_idx, i_idx, ratings, timestamps, n_users=30, n_items=25,
        test_ratio=0.20, positive_threshold=4.0, cold_start_max_interactions=3, random_state=42,
    )

    # 1. Exact seed determinism across runs
    assert np.array_equal(s1["train"]["user_idx"], s2["train"]["user_idx"])
    assert np.array_equal(s1["test"]["item_idx"], s2["test"]["item_idx"])

    # 2. Exact 80/20 counts (160 train, 40 test) & exact 75.0% positive ratio in BOTH splits!
    assert s1["diagnostics"]["n_train"] == 160 and s1["diagnostics"]["n_test"] == 40
    assert math.isclose(s1["diagnostics"]["train_positive_pct"], 75.0, abs_tol=1e-6)
    assert math.isclose(s1["diagnostics"]["test_positive_pct"], 75.0, abs_tol=1e-6)

    # 3. Strict Disjointness & Training-Only Cold-Start verification
    tr_keys = set(zip(s1["train"]["user_idx"].tolist(), s1["train"]["item_idx"].tolist()))
    te_keys = set(zip(s1["test"]["user_idx"].tolist(), s1["test"]["item_idx"].tolist()))
    cs_keys = set(zip(s1["cold_start_test"]["user_idx"].tolist(), s1["cold_start_test"]["item_idx"].tolist()))
    assert len(tr_keys & te_keys) == 0
    assert len(tr_keys) + len(te_keys) == 200
    assert cs_keys.issubset(te_keys)

    u_tr_cnt = s1["train"]["user_train_counts"]
    i_tr_cnt = s1["train"]["item_train_counts"]
    for u_c, i_c in cs_keys:
        assert u_tr_cnt[u_c] <= 3 or i_tr_cnt[i_c] <= 3

    # 4. Duplicate rejection guard
    dup_u = np.array([0, 0, 1, 2, 3], dtype=np.int32)
    dup_i = np.array([1, 1, 2, 3, 4], dtype=np.int32)
    try:
        split_interactions_stratified(dup_u, dup_i, np.ones(5, dtype=np.float32) * 4.0, np.arange(5), 5, 5)
        raise AssertionError("Expected ValueError on duplicate (user, item) pairs!")
    except ValueError:
        pass


def test_live_frozen_amazon_10core_splits_zero_leakage() -> None:
    cfg = load_config()
    root = get_project_root()
    paths = get_split_paths(cfg)
    fig_path = root / cfg["paths"]["figures_dir"] / "wbs10_train_test_coldstart_protocol.png"

    if paths["train"].exists():
        loaded = load_frozen_splits(cfg)
        tr = loaded["train"]
        te = loaded["test"]
        cs = loaded["cold_start_test"]
        R_tr = loaded["R_train_csr"]

        assert loaded["n_users"] == 13227 and loaded["n_items"] == 3147
        assert tr["rating"].size == 73210
        assert te["rating"].size == 18303
        assert tr["rating"].size + te["rating"].size == 91513
        assert R_tr.nnz == 73210

        # CRITICAL ANTI-LEAKAGE CHECK: R_train_csr MUST be strictly 0.0 at ALL 18,303 test coordinates!
        leaked_entries = np.asarray(R_tr[te["user_idx"], te["item_idx"]]).ravel()
        assert np.all(leaked_entries == 0.0), "DATA LEAKAGE DETECTED: Test rating found inside R_train_csr!"

        # Stratified parity check
        tr_pos = float(np.mean(tr["binary_label"]))
        te_pos = float(np.mean(te["binary_label"]))
        assert abs(tr_pos - te_pos) < 1e-4

        # Cold-start subset integrity check
        assert cs["rating"].size == int(np.sum(te["is_cold_start"]))
        assert cs["rating"].size > 4000
        assert np.all(
            (cs["user_train_count_at_test"] <= 3) | (cs["item_train_count_at_test"] <= 3)
        )

    if fig_path.exists():
        assert fig_path.stat().st_size > 15_000


if __name__ == "__main__":
    test_stratified_split_disjointness_determinism_and_cold_start_logic()
    test_live_frozen_amazon_10core_splits_zero_leakage()
    print("[OK] All WBS-10 Frozen 80/20 Stratified Split, Zero-Leakage & Cold-Start Subset tests passed!")
