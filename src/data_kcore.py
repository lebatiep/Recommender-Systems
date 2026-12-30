"""Module 1A: Raw Data Cleaning, Iterative Bipartite K-Core Filtering & Enriched Export.

Owners:
  - WBS-07 (Data Cleaning, Deduplication, Iterative K-Core 5/10/15 & Table 1 Stats): Trung Dũng (Reviewed by Leader Tiệp)
  - WBS-08..09 (Statistical EDA & TF-IDF / Side-Feature Scaling): Trung Dũng

Slide References:
  - Chapter 2: Data Preparation and Analysis (Dr. Nhat-Quang Doan)
    * Slides 11–14: Data Cleaning — fixing missing, out-of-range, inconsistent, and duplicate records
    * Slide 15: Outlier validation & K-Core algorithm on UCSD Amazon (`https://jmcauley.ucsd.edu/data/amazon/`)

Standardized Artifact Contract (`data/processed/amazon_{5,10,15}core.npz`):
  - `user_idx` (int32, [nnz], 0..N-1), `item_idx` (int32, [nnz], 0..M-1)
  - `rating` (float32, [nnz]), `timestamp` (int64, [nnz])
  - `unique_user_ids` (U32, [N]), `unique_item_ids` (U32, [M])
  - `item_categories` (U64, [M] — fine-grained Level-3 accessory class e.g. 'Basic Cases', 'Chargers')
  - `item_coarse_categories` (U64, [M] — Level-2 category e.g. 'Cases', 'Accessories', 'Cell Phones')
  - `item_prices` (float32, [M] — float USD or NaN if missing in raw metadata)
  - `item_brands` (U64, [M]), `item_titles` (U256, [M])
  - `item_text_corpus` (U1200, [M] — concatenated title + brand + category + customer review snippets for WBS-09 TF-IDF)
  - `meta_summary` (int64, [6] — [n_users, n_items, n_ratings, k_user, k_item, n_pruning_iters])
"""

from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config_loader import get_project_root, load_config
from .download_data import (
    iter_amazon_metadata_gz,
    iter_amazon_reviews_gz,
    load_movielens_100k,
)
from .protocol import RuntimeTimer


# ==============================================================================
# 1. DATA CLEANING & DEDUPLICATION (Chapter 2 Slides 11–15)
# ==============================================================================
def clean_and_deduplicate_interactions(
    records: Iterable[dict[str, Any]],
    rating_scale: tuple[float, float] = (1.0, 5.0),
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Clean raw interaction records: drop missing IDs, out-of-range ratings, and duplicate (user, item) pairs.

    Deduplication Policy:
      When a user submits multiple reviews for the same item, retain the latest review (highest `timestamp`;
      tie-break: latest occurrence in stream) so the interaction matrix R contains at most one entry per (u, i).
    """
    r_min, r_max = float(rating_scale[0]), float(rating_scale[1])
    raw_count = 0
    dropped_missing_id = 0
    dropped_invalid_rating = 0
    duplicate_overwrites = 0

    dedup_map: dict[tuple[str, str], dict[str, Any]] = {}

    for rec in records:
        raw_count += 1
        uid = str(rec.get("user_id", "") or "").strip()
        iid = str(rec.get("item_id", "") or "").strip()
        if not uid or not iid:
            dropped_missing_id += 1
            continue

        raw_r = rec.get("rating")
        try:
            r_val = float(raw_r)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            dropped_invalid_rating += 1
            continue

        if not math.isfinite(r_val) or r_val < r_min or r_val > r_max:
            dropped_invalid_rating += 1
            continue

        try:
            ts = int(rec.get("timestamp", 0) or 0)
        except (TypeError, ValueError):
            ts = 0

        clean_rec = {
            "user_id": uid,
            "item_id": iid,
            "rating": r_val,
            "timestamp": ts,
            "review_text": str(rec.get("review_text", "") or "").strip(),
            "summary": str(rec.get("summary", "") or "").strip(),
        }

        key = (uid, iid)
        prev = dedup_map.get(key)
        if prev is not None:
            duplicate_overwrites += 1
            if ts >= int(prev["timestamp"]):
                dedup_map[key] = clean_rec
        else:
            dedup_map[key] = clean_rec

    cleaned_list = list(dedup_map.values())
    report = {
        "raw_count": raw_count,
        "dropped_missing_id": dropped_missing_id,
        "dropped_invalid_rating": dropped_invalid_rating,
        "duplicate_pairs_removed": duplicate_overwrites,
        "clean_unique_count": len(cleaned_list),
    }
    return cleaned_list, report


# ==============================================================================
# 2. ITERATIVE BIPARTITE K-CORE FILTERING (Chapter 2 Slide 15)
# ==============================================================================
def iterative_kcore_filter(
    records: list[dict[str, Any]],
    min_user_interactions: int = 10,
    min_item_interactions: int = 10,
    max_iters: int = 500,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Iteratively prune users with degree < K_user and items with degree < K_item until fixed-point convergence.

    Supports both:
      - Symmetric `(K, K)`-Core (`min_user_interactions = K, min_item_interactions = K`), and
      - Anchored Bipartite `(K_u, K_i)`-Core (`min_user_interactions = 5, min_item_interactions = K`),
        preventing bipartite percolation collapse at K = 15 on sparse e-commerce categories while
        preserving realistic low-activity users for downstream Cold-Start evaluation.
    """
    if min_user_interactions < 1 or min_item_interactions < 1:
        raise ValueError("min_user_interactions and min_item_interactions must be >= 1.")

    current = list(records)
    history: list[dict[str, int]] = []
    it = 0

    while it < max_iters:
        it += 1
        u_deg = Counter(r["user_id"] for r in current)
        i_deg = Counter(r["item_id"] for r in current)

        history.append({
            "iteration": it,
            "n_users": len(u_deg),
            "n_items": len(i_deg),
            "n_ratings": len(current),
        })

        nxt = [
            r
            for r in current
            if u_deg[r["user_id"]] >= min_user_interactions
            and i_deg[r["item_id"]] >= min_item_interactions
        ]
        if len(nxt) == len(current):
            break
        current = nxt

    if not current:
        return [], {
            "k_user": min_user_interactions,
            "k_item": min_item_interactions,
            "n_iterations": it,
            "n_users": 0,
            "n_items": 0,
            "n_ratings": 0,
            "sparsity_pct": 100.0,
            "rating_mean": 0.0,
            "rating_std": 0.0,
            "min_user_degree": 0,
            "min_item_degree": 0,
            "history": history,
        }

    final_u_deg = Counter(r["user_id"] for r in current)
    final_i_deg = Counter(r["item_id"] for r in current)
    n_u = len(final_u_deg)
    n_i = len(final_i_deg)
    n_r = len(current)
    ratings_arr = np.array([r["rating"] for r in current], dtype=np.float64)
    sparsity_pct = 100.0 * (1.0 - n_r / float(n_u * n_i))

    stats = {
        "k_user": int(min_user_interactions),
        "k_item": int(min_item_interactions),
        "n_iterations": it,
        "n_users": n_u,
        "n_items": n_i,
        "n_ratings": n_r,
        "sparsity_pct": sparsity_pct,
        "rating_mean": float(ratings_arr.mean()),
        "rating_std": float(ratings_arr.std()),
        "min_user_degree": int(min(final_u_deg.values())),
        "min_item_degree": int(min(final_i_deg.values())),
        "history": history,
    }
    return current, stats


# ==============================================================================
# 3. CONTIGUOUS INDEXING, METADATA ENRICHMENT & NPZ PERSISTENCE
# ==============================================================================
def _extract_fine_and_coarse_category(cat_path: list[str], fallback: str = "Unknown") -> tuple[str, str]:
    """Return `(fine_level3_category, coarse_level2_category)` from UCSD metadata `category_path`."""
    if not cat_path:
        return fallback, fallback
    coarse = cat_path[1] if len(cat_path) >= 2 else cat_path[0]
    fine = cat_path[2] if len(cat_path) >= 3 else coarse
    return fine, coarse


def build_kcore_npz_payload(
    records: list[dict[str, Any]],
    metadata_by_asin: dict[str, dict[str, Any]],
    k_user: int,
    k_item: int,
    n_pruning_iters: int,
    max_corpus_chars: int = 1200,
) -> dict[str, np.ndarray]:
    """Encode surviving interactions to zero-based indices `0..N-1`, `0..M-1` and attach item metadata."""
    if not records:
        raise ValueError("Cannot build NPZ payload from an empty K-core interaction set.")

    unique_users = sorted({r["user_id"] for r in records})
    unique_items = sorted({r["item_id"] for r in records})
    u_to_idx = {u: idx for idx, u in enumerate(unique_users)}
    i_to_idx = {i: idx for idx, i in enumerate(unique_items)}

    n_r = len(records)
    n_u = len(unique_users)
    n_i = len(unique_items)

    user_idx = np.empty(n_r, dtype=np.int32)
    item_idx = np.empty(n_r, dtype=np.int32)
    ratings = np.empty(n_r, dtype=np.float32)
    timestamps = np.empty(n_r, dtype=np.int64)

    # Collect short review text snippets per item for WBS-09 TF-IDF representation
    review_snippets_by_item: list[list[str]] = [[] for _ in range(n_i)]

    for pos, rec in enumerate(records):
        ui = u_to_idx[rec["user_id"]]
        ii = i_to_idx[rec["item_id"]]
        user_idx[pos] = ui
        item_idx[pos] = ii
        ratings[pos] = float(rec["rating"])
        timestamps[pos] = int(rec["timestamp"])

        if len(review_snippets_by_item[ii]) < 8:
            summary = rec.get("summary", "")
            rtext = rec.get("review_text", "")
            snippet = f"{summary} {rtext[:140]}".strip()
            if snippet:
                review_snippets_by_item[ii].append(snippet)

    item_categories: list[str] = []
    item_coarse_categories: list[str] = []
    item_prices = np.full(n_i, np.nan, dtype=np.float32)
    item_brands: list[str] = []
    item_titles: list[str] = []
    item_text_corpus: list[str] = []

    for ii, asin in enumerate(unique_items):
        meta = metadata_by_asin.get(asin, {})
        cat_path = meta.get("category_path", [])
        fine_cat, coarse_cat = _extract_fine_and_coarse_category(
            cat_path,
            fallback=str(meta.get("category", "Unknown") or "Unknown"),
        )
        title = str(meta.get("title", "") or "").strip()
        brand = str(meta.get("brand", "") or "").strip()
        desc = str(meta.get("description", "") or "").strip()
        price_val = meta.get("price")
        if price_val is not None and math.isfinite(float(price_val)):
            item_prices[ii] = float(price_val)

        item_categories.append(fine_cat)
        item_coarse_categories.append(coarse_cat)
        item_brands.append(brand)
        item_titles.append(title[:256])

        combined_text = " ".join(
            part
            for part in (
                title,
                brand,
                fine_cat,
                desc[:300],
                " ".join(review_snippets_by_item[ii]),
            )
            if part
        )
        item_text_corpus.append(combined_text[:max_corpus_chars])

    meta_summary = np.array([n_u, n_i, n_r, k_user, k_item, n_pruning_iters], dtype=np.int64)

    return {
        "user_idx": user_idx,
        "item_idx": item_idx,
        "rating": ratings,
        "timestamp": timestamps,
        "unique_user_ids": np.asarray(unique_users, dtype="U32"),
        "unique_item_ids": np.asarray(unique_items, dtype="U32"),
        "item_categories": np.asarray(item_categories, dtype="U64"),
        "item_coarse_categories": np.asarray(item_coarse_categories, dtype="U64"),
        "item_prices": item_prices,
        "item_brands": np.asarray(item_brands, dtype="U64"),
        "item_titles": np.asarray(item_titles, dtype="U256"),
        "item_text_corpus": np.asarray(item_text_corpus, dtype=f"U{max_corpus_chars}"),
        "meta_summary": meta_summary,
    }


def save_kcore_npz(output_path: str | Path, payload: dict[str, np.ndarray]) -> Path:
    """Persist compressed `.npz` K-core dataset deterministically."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    return out


def load_kcore_npz(input_path: str | Path) -> dict[str, np.ndarray]:
    """Load a persisted `.npz` K-core dataset safely (closing file handle immediately on Windows 11)."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Processed K-core dataset not found at {path}")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def _write_table1_csv(csv_path: Path, rows: list[dict[str, Any]]) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset_version",
        "k_user",
        "k_item",
        "n_pruning_iters",
        "n_users",
        "n_items",
        "n_ratings",
        "sparsity_pct",
        "rating_mean",
        "rating_std",
        "side_feature_info",
        "runtime_sec",
        "owner",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})
    return csv_path


# ==============================================================================
# 4. END-TO-END WBS-07 EXECUTION PIPELINE
# ==============================================================================
def run_kcore_pipeline(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute full WBS-07 Data Cleaning, Symmetric vs. Bipartite K-Core analysis & 5/10/15-Core export."""
    config = cfg or load_config()
    root = get_project_root()
    paths_cfg = config["paths"]
    rating_scale = tuple(config["project"]["rating_scale"])
    levels = [int(k) for k in config["kcore"]["levels"]]
    min_user_floor = int(config["kcore"].get("min_user_floor", 5))

    table1_rows: list[dict[str, Any]] = []

    # 1. Benchmark Baseline: MovieLens 100K
    with RuntimeTimer() as ml_timer:
        ml = load_movielens_100k(root / paths_cfg["movielens_raw"])
    table1_rows.append({
        "dataset_version": "MovieLens 100K (Benchmark phụ)",
        "k_user": 20,
        "k_item": 1,
        "n_pruning_iters": 1,
        "n_users": ml["n_users"],
        "n_items": ml["n_items"],
        "n_ratings": ml["n_ratings"],
        "sparsity_pct": round(ml["sparsity_pct"], 4),
        "rating_mean": round(ml["rating_mean"], 4),
        "rating_std": round(ml["rating_std"], 4),
        "side_feature_info": "19 (Binary Genres)",
        "runtime_sec": round(ml_timer.elapsed_sec, 3),
        "owner": "Trung Dũng",
    })

    # 2. Stream, Clean & Deduplicate Raw Amazon Reviews
    reviews_gz = root / paths_cfg["amazon_reviews_raw"]
    meta_gz = root / paths_cfg["amazon_meta_raw"]

    with RuntimeTimer() as clean_timer:
        cleaned_records, cleaning_report = clean_and_deduplicate_interactions(
            iter_amazon_reviews_gz(reviews_gz),
            rating_scale=rating_scale,  # type: ignore[arg-type]
        )

    surviving_asins = {r["item_id"] for r in cleaned_records}
    with RuntimeTimer() as meta_timer:
        metadata_by_asin = {
            m["item_id"]: m
            for m in iter_amazon_metadata_gz(meta_gz, allowed_asins=surviving_asins)
        }

    # 3. Diagnostic Ablation: Symmetric (K, K)-Core showing Percolation Collapse at K=15
    symmetric_ablation: dict[int, dict[str, Any]] = {}
    for k_val in levels:
        _, sym_stats = iterative_kcore_filter(
            cleaned_records,
            min_user_interactions=k_val,
            min_item_interactions=k_val,
        )
        symmetric_ablation[k_val] = {
            k: v for k, v in sym_stats.items() if k != "history"
        }

    # 4. Primary Export: Bipartite (K_user >= min_user_floor, K_item >= K) for K in [5, 10, 15]
    path_key_map = {
        5: paths_cfg["kcore_5_file"],
        10: paths_cfg["kcore_10_file"],
        15: paths_cfg["kcore_15_file"],
    }
    label_map = {
        5: "Amazon Cell Phones & Accessories (5-Core)",
        10: "Amazon Cell Phones & Accessories (10-Core - Tập chuẩn)",
        15: "Amazon Cell Phones & Accessories (15-Core - Tập đặc)",
    }

    exported_stats: dict[int, dict[str, Any]] = {}
    for k_val in levels:
        k_u = min(min_user_floor, k_val)
        k_i = k_val
        with RuntimeTimer() as kc_timer:
            filtered_recs, kc_stats = iterative_kcore_filter(
                cleaned_records,
                min_user_interactions=k_u,
                min_item_interactions=k_i,
            )
            payload = build_kcore_npz_payload(
                filtered_recs,
                metadata_by_asin=metadata_by_asin,
                k_user=k_u,
                k_item=k_i,
                n_pruning_iters=kc_stats["n_iterations"],
            )
            out_file = save_kcore_npz(root / path_key_map[k_val], payload)

        n_distinct_cats = int(np.unique(payload["item_categories"]).size)
        valid_price_pct = round(100.0 * float(np.mean(~np.isnan(payload["item_prices"]))), 2)

        kc_summary = {
            "output_file": str(out_file),
            "k_user": k_u,
            "k_item": k_i,
            "n_iterations": kc_stats["n_iterations"],
            "n_users": kc_stats["n_users"],
            "n_items": kc_stats["n_items"],
            "n_ratings": kc_stats["n_ratings"],
            "sparsity_pct": round(kc_stats["sparsity_pct"], 4),
            "rating_mean": round(kc_stats["rating_mean"], 4),
            "rating_std": round(kc_stats["rating_std"], 4),
            "min_user_degree": kc_stats["min_user_degree"],
            "min_item_degree": kc_stats["min_item_degree"],
            "n_distinct_subcategories": n_distinct_cats,
            "valid_price_pct": valid_price_pct,
            "runtime_sec": round(kc_timer.elapsed_sec, 3),
        }
        exported_stats[k_val] = kc_summary

        table1_rows.append({
            "dataset_version": label_map.get(k_val, f"Amazon {k_val}-Core"),
            "k_user": k_u,
            "k_item": k_i,
            "n_pruning_iters": kc_stats["n_iterations"],
            "n_users": kc_stats["n_users"],
            "n_items": kc_stats["n_items"],
            "n_ratings": kc_stats["n_ratings"],
            "sparsity_pct": round(kc_stats["sparsity_pct"], 4),
            "rating_mean": round(kc_stats["rating_mean"], 4),
            "rating_std": round(kc_stats["rating_std"], 4),
            "side_feature_info": f"{n_distinct_cats} Subcats + Price + 300 TF-IDF (WBS-09)",
            "runtime_sec": round(kc_timer.elapsed_sec, 3),
            "owner": "Trung Dũng",
        })

    csv_out = _write_table1_csv(root / paths_cfg["metrics_dir"] / "table1_kcore_stats.csv", table1_rows)

    return {
        "cleaning_report": cleaning_report,
        "clean_time_sec": round(clean_timer.elapsed_sec, 3),
        "metadata_join_time_sec": round(meta_timer.elapsed_sec, 3),
        "metadata_matched_items": len(metadata_by_asin),
        "symmetric_kcore_ablation": symmetric_ablation,
        "exported_bipartite_kcores": exported_stats,
        "table1_csv": str(csv_out),
    }


if __name__ == "__main__":
    summary = run_kcore_pipeline()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
