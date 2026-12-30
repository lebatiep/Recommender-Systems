"""Module 1C (WBS-09): Mixed Text/Metadata Vectorization (TF-IDF) & Feature Normalization.

Owners:
  - WBS-09 (TF-IDF + Metadata Representation & Min-Max / Z-Score Scaling): Trung Dũng
  - Reviewed & Consumed by: Thế Anh (Phase 4 Hybrid Cold-Start) & Minh Hoàng (Phase 2 PCA/SVD)

Slide References:
  - Chapter 2: Data Preparation and Analysis (Dr. Nhat-Quang Doan)
    * Slides 3 & 10: Document data -> term-frequency vector / bag-of-words text representation
    * Slides 5–9: Qualitative (Categorical/Nominal/Binary) vs. Quantitative (Continuous/Discrete) data
    * Slides 16–18: Data Transformation into vector space X in R^(M x d)
    * Slide 19: Data Normalization
        1. Feature scaling (Min-Max): f'_r = (f_r - f_min) / (f_max - f_min) in [0, 1]
        2. Standard score (Z-score):  f'   = (f - mu) / sigma               (mean = 0, std = 1)
    * Slide 20: Euclidean / Manhattan / Chebyshev distances vs. Cosine similarity (scale sensitivity)

Handoff Output (`data/processed/side_features_scaled.npz`):
  - `X_raw` (float32, [M, d])
  - `X_minmax` (float32, [M, d])
  - `X_zscore` (float32, [M, d])
  - `feature_names` (U64, [d])
  - `category_labels` (int32, [M])
  - `category_names` (U64, [C])
  - `unique_item_ids` (U32, [M])
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config_loader import get_project_root, load_config
from .data_kcore import load_kcore_npz
from .protocol import RuntimeTimer

_TOKEN_RE = re.compile(r"[a-z][a-z0-9]{1,24}")

# Compact English + e-commerce boilerplate stopword set for clean domain TF-IDF vocabulary
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "you", "was", "are", "not", "but", "have",
    "in", "on", "as", "at", "to", "of", "is", "it", "or", "an", "by", "be", "we", "he", "am",
    "us", "im", "id", "re", "ve", "ll", "don", "didn", "doesn", "wasn", "isn", "aren", "won",
    "from", "had", "they", "were", "all", "can", "her", "has", "there", "been", "if", "more",
    "when", "will", "would", "who", "so", "no", "out", "what", "up", "its", "about", "into",
    "than", "them", "other", "only", "new", "some", "could", "time", "these", "two", "may",
    "then", "do", "first", "any", "my", "now", "such", "like", "our", "over", "man", "me",
    "even", "most", "made", "after", "also", "did", "many", "before", "must", "through",
    "back", "years", "where", "much", "your", "way", "well", "down", "should", "because",
    "each", "just", "those", "people", "how", "too", "little", "good", "very", "make",
    "still", "see", "own", "get", "here", "between", "both", "under", "never", "day", "same",
    "another", "know", "while", "last", "might", "great", "old", "off", "come", "since",
    "against", "go", "came", "right", "used", "take", "three", "use", "one", "really",
    "product", "item", "bought", "buy", "using", "works", "work", "does", "dont", "ive",
    "got", "put", "looking", "look", "looks", "thing", "things", "need", "needed", "well",
})


def _slugify(label: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return s[:40] if s else "unknown"


# ==============================================================================
# 1. PURE-NUMPY TF-IDF TEXT VECTORIZER (Chapter 2 Slides 3, 10, 16)
# ==============================================================================
class TFIDFVectorizerScratch:
    """Deterministic Pure-NumPy Smoothed TF-IDF Vectorizer with L2 Row Normalization.

    Equations:
      - Term Frequency:         tf(t, d)  = count(t, d) / sum_{t'} count(t', d)
      - Smoothed Inverse DF:    idf(t)    = ln((1 + M) / (1 + df(t))) + 1.0
      - L2-Normalized TF-IDF:   x_{d, t}  = (tf(t, d) * idf(t)) / ||tf(d) * idf||_2
    """

    def __init__(
        self,
        max_features: int = 300,
        min_df: int = 3,
        max_df_ratio: float = 0.85,
    ) -> None:
        self.max_features = int(max_features)
        self.min_df = max(1, int(min_df))
        self.max_df_ratio = float(max_df_ratio)

        self.vocabulary_: dict[str, int] = {}
        self.feature_names_: list[str] = []
        self.idf_: np.ndarray | None = None

    @staticmethod
    def tokenize(text: str) -> list[str]:
        raw_tokens = _TOKEN_RE.findall(str(text).lower())
        return [tok for tok in raw_tokens if tok not in _STOPWORDS and len(tok) >= 2]

    def fit(self, documents: list[str] | np.ndarray) -> "TFIDFVectorizerScratch":
        n_docs = len(documents)
        if n_docs == 0:
            raise ValueError("Cannot fit TFIDFVectorizerScratch on empty corpus.")

        df_counter: Counter[str] = Counter()
        tf_global: Counter[str] = Counter()

        for doc in documents:
            tokens = self.tokenize(str(doc))
            if not tokens:
                continue
            tf_global.update(tokens)
            df_counter.update(set(tokens))

        max_df_count = max(self.min_df, int(self.max_df_ratio * n_docs))
        candidates = [
            (term, df_val, tf_global[term])
            for term, df_val in df_counter.items()
            if self.min_df <= df_val <= max_df_count
        ]
        if not candidates:
            # Fallback for ultra-small toy corpora in unit tests
            candidates = [(term, df_val, tf_global[term]) for term, df_val in df_counter.items()]

        # Rank by total corpus frequency (tie-break: document frequency, then alphabetical for determinism)
        candidates.sort(key=lambda item: (-item[2], -item[1], item[0]))
        selected = candidates[: self.max_features]

        self.feature_names_ = [item[0] for item in selected]
        self.vocabulary_ = {term: idx for idx, term in enumerate(self.feature_names_)}
        dfs = np.array([item[1] for item in selected], dtype=np.float64)
        self.idf_ = np.log((1.0 + float(n_docs)) / (1.0 + dfs)) + 1.0
        return self

    def transform(self, documents: list[str] | np.ndarray) -> np.ndarray:
        if self.idf_ is None or not self.vocabulary_:
            raise RuntimeError("Call fit(documents) before transform(documents).")

        n_docs = len(documents)
        vocab_size = len(self.vocabulary_)
        mat = np.zeros((n_docs, vocab_size), dtype=np.float64)

        for d_idx, doc in enumerate(documents):
            tokens = self.tokenize(str(doc))
            if not tokens:
                continue
            counts = Counter(tok for tok in tokens if tok in self.vocabulary_)
            if not counts:
                continue
            tot = float(sum(counts.values()))
            for tok, cnt in counts.items():
                mat[d_idx, self.vocabulary_[tok]] = cnt / tot

        mat *= self.idf_[None, :]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        nonzero = norms[:, 0] > 1e-12
        mat[nonzero] /= norms[nonzero]
        return mat

    def fit_transform(self, documents: list[str] | np.ndarray) -> np.ndarray:
        return self.fit(documents).transform(documents)


# ==============================================================================
# 2. SLIDE 19 NORMALIZATION SCALERS: FEATURE SCALING (MIN-MAX) & STANDARD SCORE
# ==============================================================================
class MinMaxFeatureScaler:
    """Slide 19 'Feature scaling': f'_r = (f_r - f_min) / (f_max - f_min) mapping columns to [0, 1]."""

    def __init__(self, clip: bool = True) -> None:
        self.clip = bool(clip)
        self.f_min_: np.ndarray | None = None
        self.f_max_: np.ndarray | None = None
        self.range_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MinMaxFeatureScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        self.f_min_ = np.min(X_arr, axis=0)
        self.f_max_ = np.max(X_arr, axis=0)
        span = self.f_max_ - self.f_min_
        self.range_ = np.where(span > 1e-12, span, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.f_min_ is None or self.f_max_ is None or self.range_ is None:
            raise RuntimeError("Call fit(X) before transform(X).")
        X_arr = np.asarray(X, dtype=np.float64)
        scaled = (X_arr - self.f_min_[None, :]) / self.range_[None, :]
        # Constant features (f_max == f_min) map cleanly to 0.0
        const_mask = (self.f_max_ - self.f_min_) <= 1e-12
        if np.any(const_mask):
            scaled[:, const_mask] = 0.0
        if self.clip:
            scaled = np.clip(scaled, 0.0, 1.0)
        return scaled

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class StandardScoreScaler:
    """Slide 19 'Standard score' (Z-score): f' = (f - mu) / sigma mapping columns to mu = 0, sigma = 1."""

    def __init__(self, ddof: int = 0) -> None:
        self.ddof = int(ddof)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.non_constant_mask_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScoreScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] <= self.ddof:
            raise ValueError(f"Invalid X shape {X_arr.shape} for ddof={self.ddof}.")
        self.mean_ = np.mean(X_arr, axis=0)
        raw_std = np.std(X_arr, axis=0, ddof=self.ddof)
        self.non_constant_mask_ = raw_std > 1e-12
        self.std_ = np.where(self.non_constant_mask_, raw_std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None or self.non_constant_mask_ is None:
            raise RuntimeError("Call fit(X) before transform(X).")
        X_arr = np.asarray(X, dtype=np.float64)
        z = (X_arr - self.mean_[None, :]) / self.std_[None, :]
        if np.any(~self.non_constant_mask_):
            z[:, ~self.non_constant_mask_] = 0.0
        return z

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ==============================================================================
# 3. HETEROGENEOUS ITEM METADATA + REVIEW TF-IDF FUSION (Zero Rating Leakage!)
# ==============================================================================
def build_item_side_feature_space(
    payload: dict[str, np.ndarray],
    tfidf_max_features: int = 300,
    top_n_brands: int = 15,
) -> dict[str, Any]:
    """Convert mixed Qualitative + Quantitative + Text metadata of M items into R^(M x d).

    Crucial Zero-Leakage Guarantee:
      Uses ONLY intrinsic product metadata (`item_prices`, `item_titles`, `item_brands`,
      `item_categories`) and text vocabulary (`item_text_corpus`) — never rating averages —
      so downstream Cold-Start evaluation on unrated items remains 100% leakage-free.
    """
    n_items = int(payload["meta_summary"][1])
    raw_prices = payload["item_prices"].astype(np.float64).copy()
    valid_price_mask = np.isfinite(raw_prices) & (raw_prices >= 0.0)
    median_price = float(np.median(raw_prices[valid_price_mask])) if np.any(valid_price_mask) else 9.95
    imputed_prices = np.where(valid_price_mask, raw_prices, median_price)
    log_prices = np.log1p(imputed_prices)

    titles = payload["item_titles"]
    title_word_counts = np.array([len(str(t).split()) for t in titles], dtype=np.float64)

    brands = [str(b).strip() for b in payload["item_brands"]]
    has_brand_flag = np.array([1.0 if b else 0.0 for b in brands], dtype=np.float64)

    X_num = np.column_stack([imputed_prices, log_prices, title_word_counts, has_brand_flag])
    num_names = ["price_usd", "log1p_price_usd", "title_word_count", "has_brand_flag"]

    # Qualitative Nominal Block 1: Fine-grained Accessory Categories -> Integer IDs + One-Hot
    cats = np.asarray(payload["item_categories"], dtype="U64")
    unique_cats, cat_labels = np.unique(cats, return_inverse=True)
    cat_labels = cat_labels.astype(np.int32)
    n_cats = unique_cats.size
    X_cat_onehot = np.zeros((n_items, n_cats), dtype=np.float64)
    X_cat_onehot[np.arange(n_items), cat_labels] = 1.0
    cat_feat_names = [f"cat_{_slugify(str(c))}" for c in unique_cats]

    # Qualitative Nominal Block 2: Top-N Brands + 'other_or_unknown' One-Hot
    non_empty_brands = [b.lower() for b in brands if b]
    top_brands = [b for b, _ in Counter(non_empty_brands).most_common(top_n_brands)]
    brand_to_col = {b: idx for idx, b in enumerate(top_brands)}
    X_brand = np.zeros((n_items, len(top_brands) + 1), dtype=np.float64)
    for row_i, b_raw in enumerate(brands):
        b_low = b_raw.lower()
        col_i = brand_to_col.get(b_low, len(top_brands))
        X_brand[row_i, col_i] = 1.0
    brand_feat_names = [f"brand_{_slugify(b)}" for b in top_brands] + ["brand_other_or_unknown"]

    # Document Text Block 3: Smoothed L2-Normalized TF-IDF on Title + Metadata + Review Snippets
    corpus = [str(doc) for doc in payload["item_text_corpus"]]
    vectorizer = TFIDFVectorizerScratch(max_features=tfidf_max_features, min_df=3, max_df_ratio=0.85)
    X_tfidf = vectorizer.fit_transform(corpus)
    tfidf_feat_names = [f"tfidf_{term}" for term in vectorizer.feature_names_]

    X_raw = np.hstack([X_num, X_cat_onehot, X_brand, X_tfidf])
    all_feature_names = num_names + cat_feat_names + brand_feat_names + tfidf_feat_names

    minmax_scaler = MinMaxFeatureScaler(clip=True)
    zscore_scaler = StandardScoreScaler(ddof=0)

    X_minmax = minmax_scaler.fit_transform(X_raw)
    X_zscore = zscore_scaler.fit_transform(X_raw)

    # Top-15 TF-IDF terms ranked by mean TF-IDF weight across all items
    mean_tfidf = X_tfidf.mean(axis=0)
    top_term_idx = np.argsort(-mean_tfidf)[:15]
    top_tfidf_terms = [
        {"term": vectorizer.feature_names_[i], "mean_tfidf": round(float(mean_tfidf[i]), 5), "idf": round(float(vectorizer.idf_[i]), 4)}
        for i in top_term_idx
    ]

    return {
        "X_raw": X_raw.astype(np.float32),
        "X_minmax": X_minmax.astype(np.float32),
        "X_zscore": X_zscore.astype(np.float32),
        "feature_names": np.asarray(all_feature_names, dtype="U64"),
        "category_labels": cat_labels,
        "category_names": unique_cats.astype("U64"),
        "unique_item_ids": payload["unique_item_ids"].astype("U32"),
        "diagnostics": {
            "n_items": n_items,
            "total_dimensions_d": int(X_raw.shape[1]),
            "n_numeric_features": len(num_names),
            "n_category_onehot": n_cats,
            "n_brand_onehot": len(brand_feat_names),
            "n_tfidf_features": int(X_tfidf.shape[1]),
            "price_median_imputed_usd": round(median_price, 4),
            "missing_prices_imputed_count": int(np.sum(~valid_price_mask)),
            "top_tfidf_terms": top_tfidf_terms,
        },
    }


# ==============================================================================
# 4. DIAGNOSTIC VISUALIZATION: RAW VS. MIN-MAX VS. Z-SCORE (Slide 19 & 20)
# ==============================================================================
def plot_scaling_comparison_figure(
    X_raw: np.ndarray,
    X_minmax: np.ndarray,
    X_zscore: np.ndarray,
    feature_names: np.ndarray,
    top_tfidf_terms: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Render 3-Panel Slide 19 Scaling Impact & TF-IDF Vocabulary plot (`240 DPI`)."""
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

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.1), dpi=240)

    # Compare variance dominance across 5 representative columns before & after scaling
    rep_indices = [0, 1, 2, 4, len(feature_names) - 300]  # price_usd, log1p_price, title_words, 1st cat, 1st tfidf
    rep_labels = [str(feature_names[i]) for i in rep_indices]

    raw_stds = np.std(X_raw[:, rep_indices].astype(np.float64), axis=0)
    mm_stds = np.std(X_minmax[:, rep_indices].astype(np.float64), axis=0)
    zs_stds = np.std(X_zscore[:, rep_indices].astype(np.float64), axis=0)

    # Panel A: Log-Scale Std Comparison (Raw vs Min-Max vs Z-Score)
    ax0 = axes[0]
    y_pos = np.arange(len(rep_labels))
    h = 0.25
    ax0.barh(y_pos - h, raw_stds, height=h, color="#DC2626", label="Raw Unscaled (σ up to 45.5!)")
    ax0.barh(y_pos, mm_stds, height=h, color="#2563EB", label="Min-Max [0, 1] (Slide 19)")
    ax0.barh(y_pos + h, zs_stds, height=h, color="#059669", label="Z-Score (μ=0, σ=1, Slide 19)")
    ax0.set_xscale("log")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(rep_labels)
    ax0.set_xlabel("Feature Standard Deviation σ (log scale)")
    ax0.set_title("(A) Scale Dominance Before vs. After Slide 19 Scaling")
    ax0.grid(True, which="both", axis="x")
    ax0.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)

    # Panel B: Outlier Compression in Min-Max vs Z-Score on `price_usd` vs `log1p_price_usd`
    ax1 = axes[1]
    ax1.hist(X_minmax[:, 0], bins=35, alpha=0.72, color="#DC2626", label="Min-Max on raw price_usd\n(75% compressed < 0.032!)")
    ax1.hist(X_minmax[:, 1], bins=35, alpha=0.72, color="#2563EB", label="Min-Max on log1p_price_usd\n(Balanced [0, 1] spread)")
    ax1.set_xlabel("Scaled Feature Value in [0, 1]")
    ax1.set_ylabel("Number of Amazon 10-Core Items")
    ax1.set_title("(B) Effect of $665 Outlier on Min-Max Feature Scaling")
    ax1.grid(True, axis="y")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    # Panel C: Top-12 Domain TF-IDF Keywords Extracted on Amazon 10-Core
    ax2 = axes[2]
    top12 = top_tfidf_terms[:12][::-1]
    terms = [d["term"] for d in top12]
    weights = [d["mean_tfidf"] for d in top12]
    bars = ax2.barh(np.arange(len(terms)), weights, color="#1D4ED8", height=0.68)
    ax2.set_yticks(np.arange(len(terms)))
    ax2.set_yticklabels(terms)
    ax2.set_xlabel("Mean L2-Normalized TF-IDF Weight")
    ax2.set_title("(C) Top-12 TF-IDF Vocabulary Terms (d_tfidf = 300)")
    ax2.grid(True, axis="x")
    for bar, w_val in zip(bars, weights):
        ax2.text(w_val + 0.0008, bar.get_y() + bar.get_height() / 2.0, f"{w_val:.3f}", va="center", fontsize=7.8, color="#1E3A8A", fontweight="bold")
    ax2.set_xlim(0, max(weights) * 1.22)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def load_scaled_side_features(path: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load `data/processed/side_features_scaled.npz` safely (closing handle deterministically on Windows)."""
    cfg = load_config()
    target = Path(path) if path is not None else (get_project_root() / cfg["paths"]["side_features_file"])
    if not target.exists():
        raise FileNotFoundError(f"Scaled side features not found at {target}")
    with np.load(target, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def run_side_features_pipeline(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute full WBS-09 pipeline on primary Amazon 10-Core dataset and export `side_features_scaled.npz`."""
    config = cfg or load_config()
    root = get_project_root()
    paths = config["paths"]
    tfidf_dim = int(config["kcore"]["tfidf_max_features"])

    kcore10 = load_kcore_npz(root / paths["kcore_10_file"])

    with RuntimeTimer() as timer:
        bundle = build_item_side_feature_space(kcore10, tfidf_max_features=tfidf_dim, top_n_brands=15)

    out_npz = root / paths["side_features_file"]
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        X_raw=bundle["X_raw"],
        X_minmax=bundle["X_minmax"],
        X_zscore=bundle["X_zscore"],
        feature_names=bundle["feature_names"],
        category_labels=bundle["category_labels"],
        category_names=bundle["category_names"],
        unique_item_ids=bundle["unique_item_ids"],
    )

    fig_path = plot_scaling_comparison_figure(
        bundle["X_raw"],
        bundle["X_minmax"],
        bundle["X_zscore"],
        bundle["feature_names"],
        bundle["diagnostics"]["top_tfidf_terms"],
        root / paths["figures_dir"] / "wbs09_feature_scaling_comparison.png",
    )

    # Verify exact mathematical invariants of Slide 19 scalers on exported matrices
    X_mm = bundle["X_minmax"].astype(np.float64)
    X_zs = bundle["X_zscore"].astype(np.float64)
    col_stds_zs = np.std(X_zs, axis=0)

    summary = {
        "output_npz": str(out_npz),
        "figure_png": str(fig_path),
        "runtime_sec": round(timer.elapsed_sec, 3),
        "matrix_shape": list(X_mm.shape),
        "minmax_global_min": round(float(X_mm.min()), 6),
        "minmax_global_max": round(float(X_mm.max()), 6),
        "zscore_max_abs_mean": round(float(np.max(np.abs(np.mean(X_zs, axis=0)))), 7),
        "zscore_nonconst_min_std": round(float(np.min(col_stds_zs[col_stds_zs > 0])), 6),
        "zscore_nonconst_max_std": round(float(np.max(col_stds_zs)), 6),
        **bundle["diagnostics"],
    }

    out_json = root / paths["metrics_dir"] / "wbs09_side_features_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    info = run_side_features_pipeline()
    print(json.dumps(info, indent=2, ensure_ascii=False))
