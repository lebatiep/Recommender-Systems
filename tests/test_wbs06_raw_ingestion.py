"""Automated Unit & Live-Archive Integration Tests for WBS-06 (Raw Data Ingestion).

Verifies:
1. Contrast between clean relational Benchmark Data (MovieLens 100K: `u.data`, `u.item`, `u.user`)
   and multi-source messy Raw Data (UCSD Amazon `reviews_*.json.gz` + Python-literal `meta_*.json.gz`),
   matching Dr. Nhat-Quang Doan's Chapter 2 Data Preparation Slides 4 & 11–15.
2. Streaming gzip readers (`O(1)` memory) handle corrupted/incomplete lines, single-quoted Python
   dictionary literals (`ast.literal_eval`), messy price strings (`'$1,249.99'`, `''`, `None`),
   and nested category hierarchies.
3. Live verification on downloaded `data/raw/ml-100k`, `Cell_Phones_and_Accessories_5.json.gz`,
   and `meta_Cell_Phones_and_Accessories.json.gz` archives when present locally.
"""

from __future__ import annotations

import gzip
import hashlib
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import get_project_root, load_config
from src.download_data import (
    compute_file_md5,
    iter_amazon_metadata_gz,
    iter_amazon_reviews_gz,
    load_movielens_100k,
    parse_raw_json_or_python_dict,
)


def test_dual_format_json_and_python_literal_parser() -> None:
    # 1. Strict JSON line (reviews_Cell_Phones_and_Accessories_5.json.gz format)
    strict_json = '{"reviewerID": "A123", "asin": "B001", "overall": 5.0, "reviewText": "Fast charger!"}'
    obj1 = parse_raw_json_or_python_dict(strict_json)
    assert obj1 is not None and obj1["reviewerID"] == "A123" and obj1["overall"] == 5.0

    # 2. Single-quoted Python dict literal (UCSD meta_Cell_Phones_and_Accessories.json.gz format!)
    py_literal = "{'asin': 'B001', 'title': \"Anker 20W Charger\", 'price': 15.99, 'categories': [['Cell Phones & Accessories', 'Chargers']]}"
    obj2 = parse_raw_json_or_python_dict(py_literal)
    assert obj2 is not None and obj2["asin"] == "B001" and obj2["price"] == 15.99

    # 3. Corrupted / empty raw lines safely return None without crashing
    assert parse_raw_json_or_python_dict("") is None
    assert parse_raw_json_or_python_dict("{corrupted_raw_line:") is None


def test_streaming_amazon_reviews_and_messy_metadata_gz() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        rev_gz = tmp / "reviews_sample.json.gz"
        meta_gz = tmp / "meta_sample.json.gz"

        rev_lines = [
            '{"reviewerID": "U1", "asin": "I1", "overall": 5.0, "unixReviewTime": 1400000000, "helpful": [3, 4], "reviewText": "Great case"}',
            '{"reviewerID": "", "asin": "I1", "overall": 4.0}',  # Missing user -> skipped!
            "{bad_line",  # Corrupted -> skipped!
            '{"reviewerID": "U2", "asin": "I2", "overall": 2.0, "unixReviewTime": 1400000100, "reviewText": ""}',
        ]
        with gzip.open(rev_gz, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(rev_lines) + "\n")

        meta_lines = [
            "{'asin': 'I1', 'title': 'Rugged Case', 'price': '$1,219.50', 'brand': 'Spigen', 'categories': [['Cell Phones & Accessories', 'Cases', 'Basic Cases']]}",
            "{'asin': 'I2', 'title': 'No-Price Cable', 'price': '', 'categories': [['Cell Phones & Accessories', 'Accessories', 'Cables']]}",
            "{'asin': 'I3', 'title': 'Filtered Out Item', 'price': 9.99}",
        ]
        with gzip.open(meta_gz, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(meta_lines) + "\n")

        revs = list(iter_amazon_reviews_gz(rev_gz))
        assert len(revs) == 2
        assert revs[0]["user_id"] == "U1" and revs[0]["helpful_votes"] == 3 and revs[0]["total_votes"] == 4
        assert revs[1]["user_id"] == "U2" and revs[1]["rating"] == 2.0

        metas = list(iter_amazon_metadata_gz(meta_gz, allowed_asins={"I1", "I2"}))
        assert len(metas) == 2
        assert metas[0]["item_id"] == "I1" and math.isclose(metas[0]["price"], 1219.50)
        assert metas[0]["category"] == "Cases"
        assert metas[1]["item_id"] == "I2" and metas[1]["price"] is None and metas[1]["brand"] == ""

        # Check MD5 helper determinism
        expected_hash = hashlib.md5(rev_gz.read_bytes()).hexdigest()
        assert compute_file_md5(rev_gz) == expected_hash


def test_synthetic_and_live_movielens_and_amazon_archives() -> None:
    # 1. Offline synthetic MovieLens fixture check
    with tempfile.TemporaryDirectory() as tmp_dir:
        ml_tmp = Path(tmp_dir)
        (ml_tmp / "u.data").write_text(
            "1\t1\t5\t880000001\n1\t2\t3\t880000002\n2\t1\t4\t880000003\n",
            encoding="utf-8",
        )
        genres_1 = "|".join(["0"] * 18 + ["1"])
        genres_2 = "|".join(["1"] + ["0"] * 18)
        (ml_tmp / "u.item").write_text(
            f"1|Toy Story (1995)|01-Jan-1995||http://x|{genres_1}\n"
            f"2|GoldenEye (1995)|01-Jan-1995||http://y|{genres_2}\n",
            encoding="latin-1",
        )
        (ml_tmp / "u.user").write_text("1|24|M|technician|85711\n2|53|F|other|94043\n", encoding="latin-1")

        syn = load_movielens_100k(ml_tmp)
        assert syn["n_users"] == 2 and syn["n_items"] == 2 and syn["n_ratings"] == 3
        assert math.isclose(syn["sparsity_pct"], 25.0, abs_tol=1e-6)
        assert syn["genre_matrix"].shape == (2, 19)

    # 2. Live Integration Check on downloaded data/raw/* (if present on local machine)
    cfg = load_config()
    root = get_project_root()
    ml_live_dir = root / cfg["paths"]["movielens_raw"]
    amz_rev_live = root / cfg["paths"]["amazon_reviews_raw"]
    amz_meta_live = root / cfg["paths"]["amazon_meta_raw"]

    if (ml_live_dir / "u.data").exists():
        ml = load_movielens_100k(ml_live_dir)
        assert ml["n_users"] == 943
        assert ml["n_items"] == 1682
        assert ml["n_ratings"] == 100000
        assert math.isclose(round(ml["sparsity_pct"], 2), 93.70, abs_tol=1e-6)
        assert ml["genre_matrix"].shape == (1682, 19)

    if amz_rev_live.exists():
        sample_revs = list(iter_amazon_reviews_gz(amz_rev_live, max_records=500))
        assert len(sample_revs) == 500
        assert all(1.0 <= r["rating"] <= 5.0 for r in sample_revs)

    if amz_meta_live.exists():
        sample_meta = list(iter_amazon_metadata_gz(amz_meta_live, max_records=500))
        assert len(sample_meta) == 500
        assert any(m["price"] is not None for m in sample_meta)


if __name__ == "__main__":
    test_dual_format_json_and_python_literal_parser()
    test_streaming_amazon_reviews_and_messy_metadata_gz()
    test_synthetic_and_live_movielens_and_amazon_archives()
    print("[OK] All WBS-06 Raw Data Ingestion (MovieLens 100K & Amazon Cell Phones) tests passed!")
