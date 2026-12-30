"""Automated Mathematical Verification Tests for WBS-02 (Memory-Based CF & Similarity).

Verifies every formula & worked example in `report/WBS-02_Memory_Based_CF_and_Similarity.md`:
1. Exact numerical proof of Cosine vs. Pearson on the 3-User x 4-Item Amazon example:
   - An   = [3, 4, 3, ?]
   - Bình = [1, 5, 1, 1]  (Same taste trend as An, harsh scale)
   - Chi  = [5, 4, 5, 5]  (Opposite taste trend to An, generous scale)
   Proves:
     * Cosine(An, Chi)  = 46 / sqrt(2244) ≈ 0.97106 > Cosine(An, Bình) = 26 / sqrt(918) ≈ 0.85812
     * Pearson(An, Bình) = +1.00000, whereas Pearson(An, Chi) = -1.00000!
2. Adjusted Cosine invariance to additive user rating bias (strict vs. generous raters).
3. End-to-end `MemoryBasedCF` predictions in both `user` and `item` modes on sparse `csr_matrix`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.memory_cf import (
    MemoryBasedCF,
    compute_sparse_similarity_matrix,
    corated_cosine_similarity,
    corated_pearson_similarity,
)


def test_worked_example_cosine_vs_pearson_bias() -> None:
    """Verify exact hand-computed values in Section 4 of WBS-02 report."""
    an = np.array([3.0, 4.0, 3.0, np.nan])
    binh = np.array([1.0, 5.0, 1.0, 1.0])
    chi = np.array([5.0, 4.0, 5.0, 5.0])

    cos_an_binh = corated_cosine_similarity(an, binh)
    cos_an_chi = corated_cosine_similarity(an, chi)
    assert math.isclose(cos_an_binh, 26.0 / math.sqrt(918.0), rel_tol=1e-6)
    assert math.isclose(cos_an_chi, 46.0 / math.sqrt(2244.0), rel_tol=1e-6)
    # Cosine mistakenly ranks opposite-taste generous rater Chi HIGHER than true-match Bình!
    assert cos_an_chi > cos_an_binh

    pcc_an_binh = corated_pearson_similarity(an, binh)
    pcc_an_chi = corated_pearson_similarity(an, chi)
    assert math.isclose(pcc_an_binh, 1.0, abs_tol=1e-9)
    assert math.isclose(pcc_an_chi, -1.0, abs_tol=1e-9)


def test_adjusted_cosine_item_bias_invariance() -> None:
    """Verify Adjusted Cosine removes additive user rating inflation on Item-Item similarity."""
    # 4 users rating 3 items: items 0 and 1 always move identically above/below each user's mean,
    # while item 2 moves strictly opposite!
    # User base means: [2.0, 4.0, 3.0, 3.5], deltas on (i0, i1, i2): (+0.5, +0.5, -1.0) or (-0.5, -0.5, +1.0)
    R_dense = np.array([
        [2.5, 2.5, 1.0],
        [4.5, 4.5, 3.0],
        [2.5, 2.5, 4.0],
        [3.0, 3.0, 4.5],
    ])
    R_sparse = csr_matrix(R_dense)
    sim_adj = compute_sparse_similarity_matrix(
        R_sparse, mode="item", similarity="adjusted_cosine", shrinkage=0.0
    )
    assert math.isclose(sim_adj[0, 1], 1.0, abs_tol=1e-9)
    assert math.isclose(sim_adj[0, 2], -1.0, abs_tol=1e-9)


def test_memory_based_cf_user_and_item_predictions() -> None:
    """Verify User-KNN and Item-KNN predict accurately on a sparse rating matrix."""
    # User 0 (An): [3, 4, 3, 0(missing)]
    # User 1 (Bình - same taste): [1, 5, 1, 1]
    # User 2 (Chi - opposite taste): [5, 4, 5, 5]
    # User 3 (Dũng - same taste & similar scale): [3, 5, 3, 2]
    R_train = csr_matrix(np.array([
        [3.0, 4.0, 3.0, 0.0],
        [1.0, 5.0, 1.0, 1.0],
        [5.0, 4.0, 5.0, 5.0],
        [3.0, 5.0, 3.0, 2.0],
    ]))

    user_cf = MemoryBasedCF(mode="user", similarity="pearson", k=3, shrinkage=0.0).fit(R_train)
    pred_u0_i3 = user_cf.predict_one(0, 3)
    # An hates electronics like Bình & Dũng (and opposite to Chi who gave 5), so predicted score must be < 3.0!
    assert 1.0 <= pred_u0_i3 < 3.0, f"Expected low rating for An on item 3, got {pred_u0_i3}"

    item_cf = MemoryBasedCF(mode="item", similarity="adjusted_cosine", k=3, shrinkage=0.0).fit(R_train)
    batch_preds = item_cf.predict_batch(np.array([0]), np.array([3]))
    assert batch_preds.shape == (1,)
    assert 1.0 <= batch_preds[0] < 3.5


if __name__ == "__main__":
    test_worked_example_cosine_vs_pearson_bias()
    test_adjusted_cosine_item_bias_invariance()
    test_memory_based_cf_user_and_item_predictions()
    print("[OK] All WBS-02 Memory-Based CF & Similarity mathematical tests passed!")
