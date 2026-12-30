"""CLI Entry Point for WBS-06: Download & Verify Raw Amazon Cell Phones + MovieLens 100K Datasets.

Usage:
    python download_data.py
    python download_data.py --include-raw-ratings
"""

from __future__ import annotations

from src.download_data import main

if __name__ == "__main__":
    main()
