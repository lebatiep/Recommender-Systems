"""Module 1A-0 (WBS-06): Verified Raw Data Ingestion for MovieLens 100K & Amazon Cell Phones.

Owner: Trung Dũng (WBS-06) | Reviewed by: Tiệp (Team Leader)
Slide References:
  - Chapter 2: Data Preparation and Analysis (Dr. Nhat-Quang Doan)
    * Slide 3–10: Relational/matrix records, document text, qualitative vs. quantitative attributes
    * Slide 4: Pre-processed Benchmark Data (e.g., MovieLens 100K) vs. Raw Source Data
    * Slides 11–15: Multi-source raw data inconsistencies, missing attributes & UCSD Amazon repository
      (`https://jmcauley.ucsd.edu/data/amazon/`)
  - Data Mining: Clustering (Slide 8: Amazon Cell Phones and Accessories recommender task)

Key Engineering Guarantees:
  1. Strict X.509 TLS Verification (loads official RFC 5280 AIA intermediate CA certificate when needed
     for `files.grouplens.org`, never disabling SSL verification) + MD5 integrity check for MovieLens 100K.
  2. Atomic `.part` temp-file streaming downloads (`256 KB` chunks) so partial network drops never leave
     corrupted archives in `data/raw/`.
  3. O(1)-memory streaming gzip parsers handling both strict JSON lines (`reviews_*_5.json.gz`) and
     single-quoted Python dict literals (`meta_*.json.gz` via safe `ast.literal_eval`), normalizing raw
     missing prices, brands, and nested category trees.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import json
import re
import ssl
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .config_loader import get_project_root, load_config
from .protocol import RuntimeTimer

# Official Canonical Academic Endpoints (Slide 15: UCSD / Stanford SNAP & GroupLens)
MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MOVIELENS_100K_MD5 = "0e33842e24a9c977be4e0107933c0723"
# Official RFC 5280 Authority Information Access (AIA) Intermediate CA URL embedded in GroupLens's cert
GROUPLENS_AIA_INTERMEDIATE_CA_URL = "http://repository.emsign.com/certs/EEEMIncommonOVG2C.crt"

AMAZON_REVIEWS_5CORE_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "reviews_Cell_Phones_and_Accessories_5.json.gz"
)
AMAZON_METADATA_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "meta_Cell_Phones_and_Accessories.json.gz"
)
AMAZON_RAW_RATINGS_CSV_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "ratings_Cell_Phones_and_Accessories.csv"
)

CHUNK_SIZE = 256 * 1024  # 256 KB streaming buffer


# ==============================================================================
# 1. VERIFIED HTTPS DOWNLOADER WITH ATOMIC TEMP-FILE COMMIT & MD5 CHECKSUM
# ==============================================================================
def build_verified_ssl_context(url: str) -> ssl.SSLContext:
    """Create a strict X.509 verifying SSLContext; performs RFC 5280 AIA intermediate lookup for GroupLens."""
    ctx = ssl.create_default_context()
    if "files.grouplens.org" in url:
        try:
            with urllib.request.urlopen(GROUPLENS_AIA_INTERMEDIATE_CA_URL, timeout=10) as resp:
                der_bytes = resp.read()
            pem_cert = ssl.DER_cert_to_PEM_cert(der_bytes)
            ctx.load_verify_locations(cadata=pem_cert)
        except Exception:
            # Keep strict default context; if OS already caches intermediate cert it will still succeed
            pass
    return ctx


def compute_file_md5(file_path: Path) -> str:
    """Compute hex MD5 digest of a file using constant memory."""
    md5 = hashlib.md5()
    with file_path.open("rb") as fh:
        while True:
            block = fh.read(CHUNK_SIZE)
            if not block:
                break
            md5.update(block)
    return md5.hexdigest()


def download_file_verified(
    url: str,
    dest_path: Path,
    expected_md5: str | None = None,
    force: bool = False,
    timeout_sec: int = 60,
) -> dict[str, Any]:
    """Stream `url` to `dest_path` over verified TLS with atomic `.part` rename and optional MD5 check."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        if expected_md5 is not None:
            actual_md5 = compute_file_md5(dest_path)
            if actual_md5.lower() == expected_md5.lower():
                return {
                    "path": str(dest_path),
                    "status": "cached_verified",
                    "size_mb": round(dest_path.stat().st_size / (1024 * 1024), 2),
                    "elapsed_sec": 0.0,
                }
        else:
            return {
                "path": str(dest_path),
                "status": "cached",
                "size_mb": round(dest_path.stat().st_size / (1024 * 1024), 2),
                "elapsed_sec": 0.0,
            }

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    ctx = build_verified_ssl_context(url) if url.startswith("https://") else None
    req = urllib.request.Request(url, headers={"User-Agent": "USTH-ML2-Recommender-Pipeline/1.0"})

    md5 = hashlib.md5()
    bytes_written = 0
    with RuntimeTimer() as timer:
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec, context=ctx) as resp:
                with part_path.open("wb") as out_fh:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        bytes_written += len(chunk)
                        if expected_md5 is not None:
                            md5.update(chunk)

            if bytes_written == 0:
                raise RuntimeError(f"Downloaded 0 bytes from {url}")

            if expected_md5 is not None:
                digest = md5.hexdigest()
                if digest.lower() != expected_md5.lower():
                    raise ValueError(
                        f"MD5 integrity check failed for {url}: expected {expected_md5}, got {digest}"
                    )

            part_path.replace(dest_path)
        except Exception:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            raise

    return {
        "path": str(dest_path),
        "status": "downloaded",
        "size_mb": round(bytes_written / (1024 * 1024), 2),
        "elapsed_sec": round(timer.elapsed_sec, 3),
    }


def download_movielens_100k(cfg: dict[str, Any] | None = None, force: bool = False) -> Path:
    """Download & extract MovieLens 100K benchmark archive into `data/raw/ml-100k`."""
    config = cfg or load_config()
    root = get_project_root()
    ml_dir = root / config["paths"]["movielens_raw"]
    u_data_file = ml_dir / "u.data"

    if u_data_file.exists() and u_data_file.stat().st_size > 0 and not force:
        return ml_dir

    zip_path = ml_dir.parent / "ml-100k.zip"
    download_file_verified(
        url=MOVIELENS_100K_URL,
        dest_path=zip_path,
        expected_md5=MOVIELENS_100K_MD5,
        force=force,
    )

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(ml_dir.parent)

    zip_path.unlink(missing_ok=True)
    if not u_data_file.exists():
        raise FileNotFoundError(f"Extraction finished but {u_data_file} was not found.")
    return ml_dir


def download_amazon_cell_phones(
    cfg: dict[str, Any] | None = None,
    include_raw_ratings: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Download Amazon `Cell Phones and Accessories` reviews JSON.gz and metadata JSON.gz."""
    config = cfg or load_config()
    root = get_project_root()
    reviews_path = root / config["paths"]["amazon_reviews_raw"]
    meta_path = root / config["paths"]["amazon_meta_raw"]

    summary: dict[str, Any] = {}
    summary["reviews_5core"] = download_file_verified(
        url=AMAZON_REVIEWS_5CORE_URL,
        dest_path=reviews_path,
        force=force,
        timeout_sec=120,
    )
    summary["metadata"] = download_file_verified(
        url=AMAZON_METADATA_URL,
        dest_path=meta_path,
        force=force,
        timeout_sec=180,
    )
    if include_raw_ratings:
        raw_csv_path = root / config["paths"]["raw_dir"] / "ratings_Cell_Phones_and_Accessories.csv"
        summary["ratings_raw_csv"] = download_file_verified(
            url=AMAZON_RAW_RATINGS_CSV_URL,
            dest_path=raw_csv_path,
            force=force,
            timeout_sec=180,
        )
    return summary


# ==============================================================================
# 2. PRE-PROCESSED BENCHMARK PARSER: MOVIELENS 100K (Slide 4 Contrast)
# ==============================================================================
def load_movielens_100k(ml_dir: str | Path) -> dict[str, Any]:
    """Load MovieLens 100K interactions (`u.data`), movie genres (`u.item`), and users (`u.user`).

    Returns clean zero-based NumPy arrays ready for rapid pipeline verification across all 5 teammates.
    """
    base = Path(ml_dir)
    u_data = base / "u.data"
    u_item = base / "u.item"
    u_user = base / "u.user"
    if not u_data.exists():
        raise FileNotFoundError(f"MovieLens u.data not found at {u_data}")

    raw_mat = np.loadtxt(u_data, delimiter="\t", dtype=np.int64)
    user_idx = (raw_mat[:, 0] - 1).astype(np.int32)
    item_idx = (raw_mat[:, 1] - 1).astype(np.int32)
    ratings = raw_mat[:, 2].astype(np.float32)
    timestamps = raw_mat[:, 3].astype(np.int64)

    n_users = int(user_idx.max()) + 1
    n_items = int(item_idx.max()) + 1

    titles: list[str] = []
    genre_matrix_rows: list[list[int]] = []
    if u_item.exists():
        with u_item.open("r", encoding="latin-1") as fh:
            reader = csv.reader(fh, delimiter="|")
            for row in reader:
                if len(row) >= 24:
                    titles.append(row[1].strip())
                    genre_matrix_rows.append([int(v) for v in row[5:24]])

    genre_matrix = (
        np.asarray(genre_matrix_rows, dtype=np.float32)
        if genre_matrix_rows
        else np.zeros((n_items, 19), dtype=np.float32)
    )
    primary_genre = np.argmax(genre_matrix, axis=1).astype(np.int32)

    n_demographics = 0
    if u_user.exists():
        with u_user.open("r", encoding="latin-1") as fh:
            n_demographics = sum(1 for line in fh if line.strip())

    n_ratings = int(ratings.size)
    sparsity_pct = 100.0 * (1.0 - n_ratings / float(n_users * n_items))

    return {
        "user_idx": user_idx,
        "item_idx": item_idx,
        "ratings": ratings,
        "timestamps": timestamps,
        "titles": titles,
        "genre_matrix": genre_matrix,
        "primary_genre": primary_genre,
        "n_users": n_users,
        "n_items": n_items,
        "n_ratings": n_ratings,
        "n_user_profiles": n_demographics,
        "sparsity_pct": sparsity_pct,
        "rating_mean": float(np.mean(ratings)),
        "rating_std": float(np.std(ratings)),
    }


# ==============================================================================
# 3. MULTI-SOURCE RAW STREAMING PARSERS: AMAZON REVIEWS & METADATA (Slides 11–15)
# ==============================================================================
def _coerce_price(raw_price: Any) -> float | None:
    """Safely coerce messy raw Amazon price fields (`12.99`, `'$12.99'`, `''`, `None`) to float."""
    if raw_price is None:
        return None
    if isinstance(raw_price, (int, float)):
        val = float(raw_price)
        return val if (np.isfinite(val) and val >= 0.0) else None
    if isinstance(raw_price, str):
        cleaned = raw_price.strip().replace("$", "").replace(",", "")
        if not cleaned:
            return None
        try:
            val = float(cleaned)
            return val if (np.isfinite(val) and val >= 0.0) else None
        except ValueError:
            return None
    return None


def _extract_leaf_category(raw_categories: Any) -> tuple[str, list[str]]:
    """Flatten nested UCSD Amazon category tree `[['Cell Phones & Accessories', 'Cases', ...]]`."""
    if not isinstance(raw_categories, list) or not raw_categories:
        return "Unknown", []
    first_path = raw_categories[0] if isinstance(raw_categories[0], list) else raw_categories
    clean_path = [str(c).strip() for c in first_path if str(c).strip()]
    if not clean_path:
        return "Unknown", []
    # Use the 2nd-level subcategory (e.g., 'Cases', 'Accessories', 'Cell Phones') for external cluster labels,
    # or leaf if path has only 1 element.
    subcat = clean_path[1] if len(clean_path) >= 2 else clean_path[-1]
    return subcat, clean_path


def parse_raw_json_or_python_dict(line: str) -> dict[str, Any] | None:
    """Parse either strict RFC 8259 JSON (`reviews_*.json.gz`) or Python literal dict (`meta_*.json.gz`)."""
    stripped = line.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        try:
            obj = ast.literal_eval(stripped)
            return obj if isinstance(obj, dict) else None
        except (ValueError, SyntaxError):
            return None


def iter_amazon_reviews_gz(
    gz_path: str | Path,
    max_records: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream normalized interaction + text review records from `Cell_Phones_and_Accessories_5.json.gz`."""
    path = Path(gz_path)
    if not path.exists():
        raise FileNotFoundError(f"Amazon reviews archive not found at {path}")

    yielded = 0
    with gzip.open(path, mode="rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            obj = parse_raw_json_or_python_dict(line)
            if obj is None:
                continue
            uid = str(obj.get("reviewerID", "")).strip()
            iid = str(obj.get("asin", "")).strip()
            raw_rating = obj.get("overall")
            if not uid or not iid or raw_rating is None:
                continue
            try:
                rating = float(raw_rating)
            except (TypeError, ValueError):
                continue

            helpful = obj.get("helpful")
            helpful_up = int(helpful[0]) if isinstance(helpful, (list, tuple)) and len(helpful) >= 1 else 0
            helpful_tot = int(helpful[1]) if isinstance(helpful, (list, tuple)) and len(helpful) >= 2 else 0

            yield {
                "user_id": uid,
                "item_id": iid,
                "rating": rating,
                "timestamp": int(obj.get("unixReviewTime", 0) or 0),
                "review_text": str(obj.get("reviewText", "") or ""),
                "summary": str(obj.get("summary", "") or ""),
                "helpful_votes": helpful_up,
                "total_votes": helpful_tot,
            }
            yielded += 1
            if max_records is not None and yielded >= max_records:
                break


_ASIN_FAST_RE = re.compile(r"""['"]asin['"]\s*:\s*['"]([^'"]+)['"]""")


def iter_amazon_metadata_gz(
    gz_path: str | Path,
    max_records: int | None = None,
    allowed_asins: set[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream normalized product metadata from `meta_Cell_Phones_and_Accessories.json.gz`.

    Handles single-quoted Python dict literals, messy price formats, missing brands/titles,
    and nested category hierarchies (Slides 11–14: Raw Data Pre-processing).
    When `allowed_asins` is supplied, pre-filters via fast regex before `ast.literal_eval` (~15x speedup).
    """
    path = Path(gz_path)
    if not path.exists():
        raise FileNotFoundError(f"Amazon metadata archive not found at {path}")

    yielded = 0
    with gzip.open(path, mode="rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if allowed_asins is not None:
                m_asin = _ASIN_FAST_RE.search(line)
                if m_asin is not None and m_asin.group(1) not in allowed_asins:
                    continue

            obj = parse_raw_json_or_python_dict(line)
            if obj is None:
                continue
            iid = str(obj.get("asin", "")).strip()
            if not iid:
                continue
            if allowed_asins is not None and iid not in allowed_asins:
                continue

            subcat, full_cat_path = _extract_leaf_category(obj.get("categories"))
            title = str(obj.get("title", "") or "").strip()
            brand = str(obj.get("brand", "") or "").strip()
            description = str(obj.get("description", "") or "").strip()
            price = _coerce_price(obj.get("price"))

            yield {
                "item_id": iid,
                "title": title,
                "brand": brand,
                "price": price,
                "category": subcat,
                "category_path": full_cat_path,
                "description": description,
            }
            yielded += 1
            if max_records is not None and yielded >= max_records:
                break


def summarize_raw_datasets(
    cfg: dict[str, Any] | None = None,
    max_meta_records: int | None = None,
) -> dict[str, Any]:
    """Audit downloaded MovieLens 100K and raw Amazon Cell Phones datasets for WBS-06 verification."""
    config = cfg or load_config()
    root = get_project_root()

    ml_stats = load_movielens_100k(root / config["paths"]["movielens_raw"])

    reviews_path = root / config["paths"]["amazon_reviews_raw"]
    meta_path = root / config["paths"]["amazon_meta_raw"]

    users: set[str] = set()
    items: set[str] = set()
    ratings_list: list[float] = []
    empty_text_count = 0

    with RuntimeTimer() as rev_timer:
        for rec in iter_amazon_reviews_gz(reviews_path):
            users.add(rec["user_id"])
            items.add(rec["item_id"])
            ratings_list.append(rec["rating"])
            if not rec["review_text"].strip():
                empty_text_count += 1

    r_arr = np.asarray(ratings_list, dtype=np.float64)
    n_u, n_i, n_r = len(users), len(items), int(r_arr.size)
    amz_sparsity = 100.0 * (1.0 - n_r / float(max(n_u * n_i, 1)))

    meta_total = 0
    meta_matched_5core = 0
    missing_price = 0
    missing_brand = 0
    missing_title = 0
    subcat_counts: dict[str, int] = {}

    with RuntimeTimer() as meta_timer:
        for m in iter_amazon_metadata_gz(meta_path, max_records=max_meta_records):
            meta_total += 1
            if m["item_id"] in items:
                meta_matched_5core += 1
            if m["price"] is None:
                missing_price += 1
            if not m["brand"]:
                missing_brand += 1
            if not m["title"]:
                missing_title += 1
            cat = m["category"]
            subcat_counts[cat] = subcat_counts.get(cat, 0) + 1

    top_subcats = sorted(subcat_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]

    return {
        "movielens_100k": {
            "n_users": ml_stats["n_users"],
            "n_items": ml_stats["n_items"],
            "n_ratings": ml_stats["n_ratings"],
            "sparsity_pct": round(ml_stats["sparsity_pct"], 4),
            "rating_mean": round(ml_stats["rating_mean"], 4),
            "rating_std": round(ml_stats["rating_std"], 4),
            "n_genres": int(ml_stats["genre_matrix"].shape[1]),
        },
        "amazon_reviews_raw": {
            "n_users": n_u,
            "n_items": n_i,
            "n_reviews": n_r,
            "sparsity_pct": round(amz_sparsity, 4),
            "rating_mean": round(float(r_arr.mean()), 4) if n_r > 0 else 0.0,
            "rating_std": round(float(r_arr.std()), 4) if n_r > 0 else 0.0,
            "empty_review_text_count": empty_text_count,
            "parse_time_sec": round(rev_timer.elapsed_sec, 3),
        },
        "amazon_metadata_raw": {
            "n_meta_items": meta_total,
            "matched_5core_items": meta_matched_5core,
            "coverage_5core_pct": round(100.0 * meta_matched_5core / max(n_i, 1), 2),
            "missing_price_pct": round(100.0 * missing_price / max(meta_total, 1), 2),
            "missing_brand_pct": round(100.0 * missing_brand / max(meta_total, 1), 2),
            "missing_title_pct": round(100.0 * missing_title / max(meta_total, 1), 2),
            "top_subcategories": top_subcats,
            "parse_time_sec": round(meta_timer.elapsed_sec, 3),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="WBS-06: Download & audit MovieLens 100K and UCSD Amazon Cell Phones & Accessories raw datasets."
    )
    parser.add_argument("--force", action="store_true", help="Re-download archives even if cached.")
    parser.add_argument(
        "--include-raw-ratings",
        action="store_true",
        help="Also download the 134 MB unfiltered 1-core ratings_Cell_Phones_and_Accessories.csv.",
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip full streaming schema & missing-value audit after downloading.",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    print("[WBS-06] 1/3 Downloading & verifying MovieLens 100K benchmark (GroupLens)...")
    ml_dir = download_movielens_100k(cfg, force=args.force)
    print(f"      -> Ready at: {ml_dir}")

    print("[WBS-06] 2/3 Downloading & verifying UCSD/SNAP Amazon Cell Phones & Accessories raw archives...")
    dl_info = download_amazon_cell_phones(
        cfg,
        include_raw_ratings=args.include_raw_ratings,
        force=args.force,
    )
    for key, info in dl_info.items():
        print(f"      -> {key}: {info['status']} ({info['size_mb']} MB in {info['elapsed_sec']}s) -> {info['path']}")

    if not args.skip_audit:
        print("[WBS-06] 3/3 Running full streaming audit on raw reviews & Python-literal metadata...")
        report = summarize_raw_datasets(cfg)
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
