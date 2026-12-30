"""Shared Zero-Leakage Split Builder & Frozen Split Loader (WBS-01 & WBS-10 — Leader Tiệp & Trung Dũng).

Slide & Labwork References:
  - Data Mining: Classification I (Dr. Nhat-Quang Doan)
    * Slide 10: Supervised Learning Notions — strictly disjoint training set X and unseen test object x_0 not in X
    * Slides 11–14: Overfitting prevention & complementary Train / Validation-Test partitioning
  - Labwork Classification II (Section 1: Decision Tree)
    * "Divide the original dataset into two disjoint subsets: a training set (80%) and a testing set (20%).
       Use stratified sampling whenever appropriate."
  - Frozen Project Protocol (`config.yaml`):
    * `random_state = 42`, `train_ratio = 0.80`, `test_ratio = 0.20`
    * `positive_rating_threshold = 4.0` (Binary relevance label y in {0, 1})
    * `cold_start_max_interactions = 3` (Test interactions where user or item has <= 3 training ratings)

Ensures all 5 teammates load the EXACT same 80/20 Train/Test split, sparse `R_train_csr` matrix,
and Cold-Start evaluation subset with mathematically verified zero data leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix

from .config_loader import get_project_root, load_config
from .data_kcore import load_kcore_npz
from .protocol import RuntimeTimer


def build_sparse_interaction_matrix(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_items: int,
) -> csr_matrix:
    """Construct a CSR sparse User x Item rating matrix R of shape (n_users, n_items)."""
    return csr_matrix(
        (np.asarray(ratings, dtype=np.float32), (user_idx, item_idx)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )


def get_split_paths(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    """Return canonical paths for train, standard test, and cold-start test splits."""
    config = cfg or load_config()
    root = get_project_root()
    p = config["paths"]
    return {
        "train": root / p["train_ratings_file"],
        "test": root / p["test_ratings_file"],
        "cold_start_test": root / p["cold_start_test_file"],
    }


# ==============================================================================
# 1. RELEVANCE-STRATIFIED ZERO-LEAKAGE 80/20 SPLITTER & COLD-START EXTRACTOR
# ==============================================================================
def split_interactions_stratified(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    ratings: np.ndarray,
    timestamps: np.ndarray,
    n_users: int,
    n_items: int,
    test_ratio: float = 0.20,
    positive_threshold: float = 4.0,
    cold_start_max_interactions: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Partition unique `(user_idx, item_idx)` interactions into disjoint 80% Train / 20% Test + Cold-Start.

    Guarantees:
      1. Exact Disjointness (Zero Leakage): `(train_u, train_i) intersect (test_u, test_i) == empty`.
      2. Stratified Class Parity (Lab Classification II Sec. 1): identical positive ratio (`Rating >= 4.0`)
         in Train and Test.
      3. Strictly Training-Only Degree Accounting: `user_train_counts` and `item_train_counts` are counted
         exclusively on `Train` (never peering at `Test`), defining Cold-Start as
         `(user_train_count <= 3) | (item_train_count <= 3)`.
    """
    u_arr = np.asarray(user_idx, dtype=np.int32).ravel()
    i_arr = np.asarray(item_idx, dtype=np.int32).ravel()
    r_arr = np.asarray(ratings, dtype=np.float32).ravel()
    t_arr = np.asarray(timestamps, dtype=np.int64).ravel()

    n_total = r_arr.size
    if not (u_arr.size == i_arr.size == t_arr.size == n_total) or n_total < 5:
        raise ValueError("Interaction arrays must have identical length >= 5.")
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}.")

    # Encode 1D pair keys u * n_items + i to assert strict uniqueness before and disjointness after splitting
    pair_keys = u_arr.astype(np.int64) * int(n_items) + i_arr.astype(np.int64)
    if np.unique(pair_keys).size != n_total:
        raise ValueError("Input interactions contain duplicate (user_idx, item_idx) pairs; deduplicate first!")

    y_bin = (r_arr >= positive_threshold).astype(np.int32)
    pos_positions = np.flatnonzero(y_bin == 1)
    neg_positions = np.flatnonzero(y_bin == 0)

    rng = np.random.default_rng(random_state)
    pos_perm = pos_positions.copy()
    neg_perm = neg_positions.copy()
    rng.shuffle(pos_perm)
    rng.shuffle(neg_perm)

    n_pos_test = int(round(test_ratio * pos_perm.size))
    n_neg_test = int(round(test_ratio * neg_perm.size))

    test_pos = np.sort(np.concatenate([pos_perm[:n_pos_test], neg_perm[:n_neg_test]]))
    train_mask = np.ones(n_total, dtype=bool)
    train_mask[test_pos] = False
    train_pos = np.flatnonzero(train_mask)

    # Mathematical anti-leakage assertion: disjoint keys & complete partition
    assert train_pos.size + test_pos.size == n_total
    assert np.intersect1d(pair_keys[train_pos], pair_keys[test_pos]).size == 0

    # Compute entity interaction histories EXCLUSIVELY from the Training set
    user_train_counts = np.bincount(u_arr[train_pos], minlength=n_users).astype(np.int32)
    item_train_counts = np.bincount(i_arr[train_pos], minlength=n_items).astype(np.int32)

    test_u_hist = user_train_counts[u_arr[test_pos]]
    test_i_hist = item_train_counts[i_arr[test_pos]]
    cold_mask = (test_u_hist <= cold_start_max_interactions) | (test_i_hist <= cold_start_max_interactions)
    cold_pos = test_pos[cold_mask]

    meta_dims = np.array([n_users, n_items], dtype=np.int64)

    train_payload = {
        "user_idx": u_arr[train_pos],
        "item_idx": i_arr[train_pos],
        "rating": r_arr[train_pos],
        "timestamp": t_arr[train_pos],
        "binary_label": y_bin[train_pos],
        "user_train_counts": user_train_counts,
        "item_train_counts": item_train_counts,
        "n_dims": meta_dims,
    }

    test_payload = {
        "user_idx": u_arr[test_pos],
        "item_idx": i_arr[test_pos],
        "rating": r_arr[test_pos],
        "timestamp": t_arr[test_pos],
        "binary_label": y_bin[test_pos],
        "is_cold_start": cold_mask.astype(bool),
        "user_train_count_at_test": test_u_hist,
        "item_train_count_at_test": test_i_hist,
        "n_dims": meta_dims,
    }

    cold_payload = {
        "user_idx": u_arr[cold_pos],
        "item_idx": i_arr[cold_pos],
        "rating": r_arr[cold_pos],
        "timestamp": t_arr[cold_pos],
        "binary_label": y_bin[cold_pos],
        "user_train_count_at_test": user_train_counts[u_arr[cold_pos]],
        "item_train_count_at_test": item_train_counts[i_arr[cold_pos]],
        "n_dims": meta_dims,
    }

    # Breakdown of Test interactions by minimum entity training history (0, 1, 2, 3, >=4)
    min_hist_at_test = np.minimum(test_u_hist, test_i_hist)
    hist_buckets = {
        "0_train_ratings_strict_new": int(np.sum(min_hist_at_test == 0)),
        "1_train_rating": int(np.sum(min_hist_at_test == 1)),
        "2_train_ratings": int(np.sum(min_hist_at_test == 2)),
        "3_train_ratings": int(np.sum(min_hist_at_test == 3)),
        "4plus_warm_ratings": int(np.sum(min_hist_at_test >= 4)),
    }

    diagnostics = {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "n_total_interactions": int(n_total),
        "n_train": int(train_pos.size),
        "n_test": int(test_pos.size),
        "n_cold_start_test": int(cold_pos.size),
        "n_warm_test": int(test_pos.size - cold_pos.size),
        "train_ratio_actual": round(float(train_pos.size / n_total), 6),
        "test_ratio_actual": round(float(test_pos.size / n_total), 6),
        "cold_start_share_of_test_pct": round(100.0 * float(cold_pos.size / max(test_pos.size, 1)), 2),
        "train_positive_pct": round(100.0 * float(np.mean(y_bin[train_pos])), 4),
        "test_positive_pct": round(100.0 * float(np.mean(y_bin[test_pos])), 4),
        "cold_start_positive_pct": round(100.0 * float(np.mean(y_bin[cold_pos])), 4) if cold_pos.size > 0 else 0.0,
        "train_rating_mean": round(float(np.mean(r_arr[train_pos])), 4),
        "test_rating_mean": round(float(np.mean(r_arr[test_pos])), 4),
        "cold_start_rating_mean": round(float(np.mean(r_arr[cold_pos])), 4) if cold_pos.size > 0 else 0.0,
        "train_matrix_sparsity_pct": round(100.0 * (1.0 - train_pos.size / float(n_users * n_items)), 4),
        "users_in_cold_start_regime_count": int(np.sum(user_train_counts <= cold_start_max_interactions)),
        "users_strict_zero_train_count": int(np.sum(user_train_counts == 0)),
        "items_in_cold_start_regime_count": int(np.sum(item_train_counts <= cold_start_max_interactions)),
        "test_history_bucket_breakdown": hist_buckets,
    }

    return {
        "train": train_payload,
        "test": test_payload,
        "cold_start_test": cold_payload,
        "diagnostics": diagnostics,
    }


# ==============================================================================
# 2. PERSISTENCE & UNIFIED TEAMMATE LOADER API (WBS-11..30)
# ==============================================================================
def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen split file missing at {path}. Run `python -m src.data_loader` first!"
        )
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def load_frozen_splits(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load frozen 80% Train, 20% Test, Cold-Start Test & sparse `R_train_csr` for all models.

    Every teammate in WBS-11..30 calls this single function to guarantee 100% fair comparison.
    """
    paths = get_split_paths(cfg)
    train_d = _load_npz_dict(paths["train"])
    test_d = _load_npz_dict(paths["test"])
    cold_d = _load_npz_dict(paths["cold_start_test"])

    n_users, n_items = [int(v) for v in train_d["n_dims"]]
    R_train_csr = build_sparse_interaction_matrix(
        train_d["user_idx"],
        train_d["item_idx"],
        train_d["rating"],
        n_users=n_users,
        n_items=n_items,
    )

    return {
        "train": train_d,
        "test": test_d,
        "cold_start_test": cold_d,
        "R_train_csr": R_train_csr,
        "n_users": n_users,
        "n_items": n_items,
        "user_train_counts": train_d["user_train_counts"],
        "item_train_counts": train_d["item_train_counts"],
    }


# ==============================================================================
# 3. PROTOCOL DIAGNOSTIC VISUALIZATION (results/figures/wbs10_*.png)
# ==============================================================================
def plot_split_and_cold_start_protocol(
    train_payload: dict[str, np.ndarray],
    test_payload: dict[str, np.ndarray],
    diagnostics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Render 3-Panel Stratified 80/20 Split & Cold-Start Regime diagnostic chart (`240 DPI`)."""
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#475569",
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0), dpi=240)

    # Panel A: Stratified Positive vs Negative Interaction Counts across Splits
    ax0 = axes[0]
    split_labels = ["Train Set\n(80.0%)", "Standard Test\n(20.0%)", "Cold-Start Test\n(≤ 3 Train Ratings)"]
    totals = [diagnostics["n_train"], diagnostics["n_test"], diagnostics["n_cold_start_test"]]
    pos_pcts = [
        diagnostics["train_positive_pct"],
        diagnostics["test_positive_pct"],
        diagnostics["cold_start_positive_pct"],
    ]
    pos_cnts = [int(round(t * p / 100.0)) for t, p in zip(totals, pos_pcts)]
    neg_cnts = [t - p for t, p in zip(totals, pos_cnts)]

    x0 = np.arange(len(split_labels))
    ax0.bar(x0, pos_cnts, width=0.50, color="#1D4ED8", label="Positive (Rating ≥ 4.0)")
    ax0.bar(x0, neg_cnts, width=0.50, bottom=pos_cnts, color="#F97316", label="Negative (Rating < 4.0)")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(split_labels)
    ax0.set_ylabel("Number of Interactions")
    ax0.set_ylim(0, max(totals) * 1.16)
    ax0.set_title("(A) Stratified 80/20 Split & Class Parity")
    ax0.grid(True, axis="y")
    ax0.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    for idx, (tot, pp) in enumerate(zip(totals, pos_pcts)):
        ax0.text(
            idx,
            tot + 1300,
            f"{tot:,}\n({pp:.2f}% Pos)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel B: Cold-Start vs Warm Test Breakdown by Minimum Entity Training History
    ax1 = axes[1]
    buckets = diagnostics["test_history_bucket_breakdown"]
    b_labels = ["0 (New)", "1 Rating", "2 Ratings", "3 Ratings", "≥ 4 (Warm)"]
    b_vals = [
        buckets["0_train_ratings_strict_new"],
        buckets["1_train_rating"],
        buckets["2_train_ratings"],
        buckets["3_train_ratings"],
        buckets["4plus_warm_ratings"],
    ]
    b_colors = ["#DC2626", "#EA580C", "#D97706", "#F59E0B", "#059669"]
    xb = np.arange(len(b_labels))
    bars = ax1.bar(xb, b_vals, width=0.56, color=b_colors)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(b_labels, rotation=15)
    ax1.set_ylabel("Test Set Interactions")
    ax1.set_ylim(0, max(b_vals) * 1.16)
    ax1.set_title("(B) Test Set Breakdown: Cold-Start (≤ 3) vs. Warm (≥ 4)")
    ax1.grid(True, axis="y")
    for bar, val in zip(bars, b_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 220,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel C: Item Train Degree vs Test Degree Proportionality (Zero-Leakage Consistency)
    ax2 = axes[2]
    n_items = int(train_payload["n_dims"][1])
    i_tr = train_payload["item_train_counts"]
    i_te = np.bincount(test_payload["item_idx"], minlength=n_items)
    ax2.scatter(i_tr, i_te, s=12, alpha=0.45, color="#2563EB", edgecolors="none", label="Items (M = 3,147)")
    max_x = float(i_tr.max())
    ax2.plot([0, max_x], [0, 0.25 * max_x], color="#DC2626", ls="--", lw=1.8, label="Expected 20/80 = 0.25 Slope")
    ax2.set_xlabel("Item Training Interactions (80% Split)")
    ax2.set_ylabel("Item Held-Out Test Interactions (20% Split)")
    ax2.set_title("(C) Item Degree Consistency Across Train & Test")
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_split_pipeline(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute WBS-10 frozen split generation on `amazon_10core.npz` and save all 3 split `.npz` files."""
    config = cfg or load_config()
    root = get_project_root()
    paths_cfg = config["paths"]
    proto_cfg = config["protocol"]
    proj_cfg = config["project"]

    kcore10 = load_kcore_npz(root / paths_cfg["kcore_10_file"])
    n_users, n_items = [int(v) for v in kcore10["meta_summary"][:2]]

    with RuntimeTimer() as timer:
        bundle = split_interactions_stratified(
            user_idx=kcore10["user_idx"],
            item_idx=kcore10["item_idx"],
            ratings=kcore10["rating"],
            timestamps=kcore10["timestamp"],
            n_users=n_users,
            n_items=n_items,
            test_ratio=float(proto_cfg["test_ratio"]),
            positive_threshold=float(proj_cfg["positive_rating_threshold"]),
            cold_start_max_interactions=int(proto_cfg["cold_start_max_interactions"]),
            random_state=int(proj_cfg["random_state"]),
        )

    split_paths = get_split_paths(config)
    for key in ("train", "test", "cold_start_test"):
        out_f = split_paths[key]
        out_f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_f, **bundle[key])

    fig_path = plot_split_and_cold_start_protocol(
        bundle["train"],
        bundle["test"],
        bundle["diagnostics"],
        root / paths_cfg["figures_dir"] / "wbs10_train_test_coldstart_protocol.png",
    )

    summary = {
        "train_file": str(split_paths["train"]),
        "test_file": str(split_paths["test"]),
        "cold_start_test_file": str(split_paths["cold_start_test"]),
        "figure_png": str(fig_path),
        "runtime_sec": round(timer.elapsed_sec, 3),
        **bundle["diagnostics"],
    }

    out_json = root / paths_cfg["metrics_dir"] / "wbs10_split_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_split_pipeline()
    print(json.dumps(result, indent=2, ensure_ascii=False))
