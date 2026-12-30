"""Automated Mathematical & Live Pipeline Tests for WBS-07 (Data Cleaning & Iterative K-Core).

Verifies:
1. `clean_and_deduplicate_interactions` (Chapter 2 Slides 11–15):
   - Filters out missing/blank user_id or item_id, NaN/non-numeric ratings, and out-of-range ratings (<1 or >5).
   - Deduplicates repeated `(user_id, item_id)` reviews by retaining the most recent timestamp.
2. `iterative_kcore_filter` (Chapter 2 Slide 15):
   - Multi-round cascading pruning: removing a degree-1 item drops a borderline user below K, which in turn
     cascades to drop another item in round 2 until exact fixed-point convergence.
   - Verifies degree invariants (`min_user_degree >= K_u` and `min_item_degree >= K_i`) and empty-graph
     handling under percolation collapse.
3. `build_kcore_npz_payload`, `save_kcore_npz`, and `load_kcore_npz`:
   - Contiguous zero-based `user_idx in [0..N-1]` and `item_idx in [0..M-1]`.
   - Metadata join (Level-3 subcategory, price NaN handling, aggregated review/title text corpus) and
     safe Windows file-handle closure.
4. Live Integration Check on `data/processed/amazon_{5,10,15}core.npz` when generated on disk.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import get_project_root, load_config
from src.data_kcore import (
    build_kcore_npz_payload,
    clean_and_deduplicate_interactions,
    iterative_kcore_filter,
    load_kcore_npz,
    save_kcore_npz,
)


def test_data_cleaning_and_latest_timestamp_deduplication() -> None:
    dirty_stream = [
        {"user_id": "U1", "item_id": "I1", "rating": 3.0, "timestamp": 100, "review_text": "Old review"},
        {"user_id": "U1", "item_id": "I1", "rating": 5.0, "timestamp": 250, "review_text": "Updated review"},
        {"user_id": "", "item_id": "I2", "rating": 4.0, "timestamp": 120},       # Missing user_id
        {"user_id": "U2", "item_id": "   ", "rating": 4.0, "timestamp": 120},    # Blank item_id
        {"user_id": "U2", "item_id": "I2", "rating": 6.5, "timestamp": 130},     # Out-of-range > 5.0
        {"user_id": "U2", "item_id": "I3", "rating": 0.0, "timestamp": 130},     # Out-of-range < 1.0
        {"user_id": "U2", "item_id": "I4", "rating": "bad", "timestamp": 130},   # Non-numeric rating
        {"user_id": "U2", "item_id": "I1", "rating": 4.0, "timestamp": 300, "summary": "Solid"},
    ]

    cleaned, report = clean_and_deduplicate_interactions(dirty_stream, rating_scale=(1.0, 5.0))
    assert report["raw_count"] == 8
    assert report["dropped_missing_id"] == 2
    assert report["dropped_invalid_rating"] == 3
    assert report["duplicate_pairs_removed"] == 1
    assert report["clean_unique_count"] == 2
    assert len(cleaned) == 2

    u1_rec = next(r for r in cleaned if r["user_id"] == "U1")
    assert math.isclose(u1_rec["rating"], 5.0) and u1_rec["timestamp"] == 250
    assert u1_rec["review_text"] == "Updated review"


def test_cascading_iterative_kcore_convergence_and_collapse() -> None:
    # Core 2x2 clique: {U1, U2} x {I1, I2} (4 edges)
    # Plus chain tail: U1-I3 (I3 has deg 1 -> pruned in iter 1!),
    #                  U3-I1, U3-I3 (once I3 is pruned in iter 1, U3 drops from deg 2 to deg 1 -> pruned in iter 2!)
    records = [
        {"user_id": "U1", "item_id": "I1", "rating": 5.0, "timestamp": 1},
        {"user_id": "U1", "item_id": "I2", "rating": 4.0, "timestamp": 2},
        {"user_id": "U2", "item_id": "I1", "rating": 4.0, "timestamp": 3},
        {"user_id": "U2", "item_id": "I2", "rating": 5.0, "timestamp": 4},
        {"user_id": "U3", "item_id": "I1", "rating": 3.0, "timestamp": 5},
        {"user_id": "U3", "item_id": "I3", "rating": 2.0, "timestamp": 6},
    ]

    # Single-pass filtering would mistakenly keep U3 (since U3 initially had degree 2),
    # whereas true iterative 2-core cascades across 3 rounds to leave ONLY the 2x2 clique!
    filtered, stats = iterative_kcore_filter(records, min_user_interactions=2, min_item_interactions=2)
    assert stats["n_iterations"] == 3
    assert stats["n_users"] == 2 and stats["n_items"] == 2 and stats["n_ratings"] == 4
    assert stats["min_user_degree"] == 2 and stats["min_item_degree"] == 2
    assert math.isclose(stats["sparsity_pct"], 0.0, abs_tol=1e-9)

    # Percolation collapse check at K = 3
    empty_recs, empty_stats = iterative_kcore_filter(records, min_user_interactions=3, min_item_interactions=3)
    assert len(empty_recs) == 0 and empty_stats["n_users"] == 0 and empty_stats["sparsity_pct"] == 100.0


def test_npz_payload_encoding_metadata_join_and_live_processed_files() -> None:
    recs = [
        {"user_id": "U_B", "item_id": "ASIN_2", "rating": 5.0, "timestamp": 10, "summary": "Fast", "review_text": "USB-C"},
        {"user_id": "U_A", "item_id": "ASIN_1", "rating": 4.0, "timestamp": 20, "summary": "Tough", "review_text": "Drop proof"},
    ]
    meta = {
        "ASIN_1": {
            "title": "Armor Case",
            "brand": "Spigen",
            "price": 14.99,
            "category_path": ["Cell Phones & Accessories", "Cases", "Basic Cases"],
        },
        "ASIN_2": {
            "title": "GaN Charger",
            "brand": "",
            "price": None,
            "category_path": ["Cell Phones & Accessories", "Accessories", "Chargers"],
        },
    }

    payload = build_kcore_npz_payload(recs, meta, k_user=1, k_item=1, n_pruning_iters=1)
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = save_kcore_npz(Path(tmp_dir) / "sample_kcore.npz", payload)
        loaded = load_kcore_npz(out_path)

    assert set(loaded["user_idx"].tolist()) == {0, 1}
    assert set(loaded["item_idx"].tolist()) == {0, 1}
    assert loaded["item_categories"].tolist() == ["Basic Cases", "Chargers"]
    assert math.isclose(float(loaded["item_prices"][0]), 14.99, rel_tol=1e-5)
    assert np.isnan(loaded["item_prices"][1])
    assert "Spigen" in str(loaded["item_text_corpus"][0]) and "Drop proof" in str(loaded["item_text_corpus"][0])

    # Live check if WBS-07 processed NPZ files exist on disk
    cfg = load_config()
    root = get_project_root()
    for path_key, expected_ki in (("kcore_5_file", 5), ("kcore_10_file", 10), ("kcore_15_file", 15)):
        f_path = root / cfg["paths"][path_key]
        if f_path.exists():
            data = load_kcore_npz(f_path)
            n_u, n_i, n_r, ku, ki, _ = data["meta_summary"].tolist()
            assert n_u > 0 and n_i > 0 and n_r > 0
            assert ki == expected_ki and ku == 5
            assert int(data["user_idx"].min()) == 0 and int(data["user_idx"].max()) == n_u - 1
            assert int(data["item_idx"].min()) == 0 and int(data["item_idx"].max()) == n_i - 1
            # Verify degree invariant directly on persisted indices
            u_counts = np.bincount(data["user_idx"], minlength=n_u)
            i_counts = np.bincount(data["item_idx"], minlength=n_i)
            assert int(u_counts.min()) >= ku
            assert int(i_counts.min()) >= ki


if __name__ == "__main__":
    test_data_cleaning_and_latest_timestamp_deduplication()
    test_cascading_iterative_kcore_convergence_and_collapse()
    test_npz_payload_encoding_metadata_join_and_live_processed_files()
    print("[OK] All WBS-07 Data Cleaning & Iterative K-Core Filtering tests passed!")
