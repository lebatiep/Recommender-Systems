"""Module 1B (WBS-08): Statistical Exploratory Data Analysis (EDA) & Long-Tail Visualization.

Owners:
  - WBS-08 (Statistical Moments, Covariance/Correlation Matrices & EDA Figures): Trung Dũng
  - Reviewed by: Minh Hoàng (Dimensionality Reduction Lead — bridging Covariance Redundancy to PCA/SVD)

Slide References:
  - Data Mining: Statistics and Dimensionality Reduction (Dr. Nhat-Quang Doan, 38 slides)
    * Slides 3–7: Dataset representation X in R^(n x d) & Dataset Quality/Relevance Questions
    * Slide 8: Mean & Population Variance (1 / n)
    * Slides 9–11: Population vs. Sample Covariance (1 / (n - 1)) & Covariance Sign Properties
    * Slides 12–15: Covariance Matrix C in R^(d x d), Redundancy vs. Diagonal Covariance Goal
    * Slide 16: Pearson Correlation Matrix cor(x, y) = cov(x, y) / (sigma_x * sigma_y)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config_loader import get_project_root, load_config
from .data_kcore import load_kcore_npz
from .download_data import load_movielens_100k


# ==============================================================================
# 1. CORE STATISTICAL OPERATORS (Exact Lecture Equations — Slides 8–16)
# ==============================================================================
def compute_descriptive_stats(x: np.ndarray) -> dict[str, float]:
    """Compute Mean, Population/Sample Variance, Std, Quantiles & Skewness (Slides 8–10)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        raise ValueError("Cannot compute descriptive statistics on empty/all-NaN array.")

    mean_val = float(np.mean(arr))
    centered = arr - mean_val
    pop_var = float(np.sum(centered * centered) / float(n))                  # Slide 8: / n
    sample_var = float(np.sum(centered * centered) / float(max(n - 1, 1)))   # Slide 10: / (n - 1)
    pop_std = float(np.sqrt(pop_var))
    sample_std = float(np.sqrt(sample_var))

    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    skew = float(np.mean((centered / max(pop_std, 1e-12)) ** 3)) if pop_std > 1e-12 else 0.0

    return {
        "count": int(n),
        "mean": mean_val,
        "pop_variance": pop_var,
        "sample_variance": sample_var,
        "pop_std": pop_std,
        "sample_std": sample_std,
        "min": float(arr.min()),
        "q25": float(q25),
        "median": float(q50),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "max": float(arr.max()),
        "skewness": skew,
    }


def compute_covariance_matrix(X: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Compute symmetric d x d Covariance Matrix C (Slides 9–12 & 14).

    - `ddof = 0`: Population covariance `(1 / n) * X_adj^T X_adj` (Slide 9 top).
    - `ddof = 1`: Sample covariance `(1 / (n - 1)) * X_adj^T X_adj` (Slide 9 bottom, 10, 14).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] <= ddof:
        raise ValueError(f"Invalid matrix shape {X_arr.shape} for ddof={ddof}.")
    X_adj = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    denom = float(X_arr.shape[0] - ddof)
    C = (X_adj.T @ X_adj) / denom
    return 0.5 * (C + C.T)


def compute_correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Compute d x d Pearson Correlation Matrix cor(x, y) = cov(x, y) / (sigma_x * sigma_y) (Slide 16)."""
    C = compute_covariance_matrix(X, ddof=1)
    diag = np.sqrt(np.maximum(np.diag(C), 0.0))
    denom = np.outer(diag, diag)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 1e-15, C / denom, 0.0)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    for j in range(corr.shape[0]):
        if diag[j] > 1e-15:
            corr[j, j] = 1.0
    return corr


def compute_long_tail_metrics(degrees: np.ndarray) -> dict[str, float]:
    """Quantify Pareto head concentration & Gini inequality of User/Item interaction counts."""
    d = np.sort(np.asarray(degrees, dtype=np.float64).ravel())[::-1]  # Descending
    d = d[d > 0]
    n = d.size
    if n == 0:
        raise ValueError("Degree array cannot be empty.")

    total = float(d.sum())
    k10 = max(1, int(round(0.10 * n)))
    k20 = max(1, int(round(0.20 * n)))
    top10_share = float(d[:k10].sum() / total)
    top20_share = float(d[:k20].sum() / total)

    # Gini concentration index on ascending sorted degrees
    asc = d[::-1]
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * asc)) / (n * total) - (n + 1.0) / n)

    return {
        "n_entities": int(n),
        "mean_degree": float(d.mean()),
        "median_degree": float(np.median(d)),
        "max_degree": float(d[0]),
        "min_degree": float(d[-1]),
        "mean_to_median_ratio": float(d.mean() / max(float(np.median(d)), 1e-9)),
        "top_10pct_interaction_share": top10_share,
        "top_20pct_interaction_share": top20_share,
        "gini_concentration": gini,
    }


# ==============================================================================
# 2. QUANTITATIVE ITEM ATTRIBUTE MATRIX FOR COVARIANCE & CORRELATION (Slides 12–16)
# ==============================================================================
def build_item_quantitative_feature_matrix(payload: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Construct M x 6 quantitative item feature table X from a processed K-core NPZ payload.

    6 Attributes (f_1 .. f_6):
      1. `log10_reviews`: log10(number of ratings for item i)
      2. `mean_rating`: average rating r_bar_i in [1, 5]
      3. `rating_std`: sample std of item i's ratings (controversy / polarization)
      4. `positive_rate`: fraction of ratings >= 4.0 (target class propensity for Phase 4)
      5. `log10_price`: log10(1 + price_usd), median-imputed for the ~1.2% missing prices
      6. `text_words`: word count of item title + aggregated customer review corpus
    """
    item_idx = payload["item_idx"]
    ratings = payload["rating"].astype(np.float64)
    n_items = int(payload["meta_summary"][1])

    counts = np.bincount(item_idx, minlength=n_items).astype(np.float64)
    sum_r = np.bincount(item_idx, weights=ratings, minlength=n_items)
    sum_r2 = np.bincount(item_idx, weights=ratings * ratings, minlength=n_items)
    pos_counts = np.bincount(item_idx, weights=(ratings >= 4.0).astype(np.float64), minlength=n_items)

    safe_counts = np.maximum(counts, 1.0)
    mean_r = sum_r / safe_counts
    # Sample variance per item: (sum r^2 - n * mean^2) / max(n - 1, 1)
    var_r = np.maximum(0.0, (sum_r2 - counts * (mean_r ** 2)) / np.maximum(counts - 1.0, 1.0))
    std_r = np.sqrt(var_r)
    pos_rate = pos_counts / safe_counts

    prices = payload["item_prices"].astype(np.float64).copy()
    valid_prices = prices[np.isfinite(prices) & (prices >= 0.0)]
    median_price = float(np.median(valid_prices)) if valid_prices.size > 0 else 10.0
    prices[~np.isfinite(prices) | (prices < 0.0)] = median_price
    log_price = np.log10(1.0 + prices)

    corpus = payload["item_text_corpus"]
    word_counts = np.array([len(str(txt).split()) for txt in corpus], dtype=np.float64)

    X_items = np.column_stack([
        np.log10(safe_counts),
        mean_r,
        std_r,
        pos_rate,
        log_price,
        word_counts,
    ])
    feature_names = [
        "log10_reviews",
        "mean_rating",
        "rating_std",
        "positive_rate",
        "log10_price",
        "text_words",
    ]
    return X_items, feature_names


# ==============================================================================
# 3. STUDIO-GRADE PUBLICATION PLOTS FOR REPORT & ORAL DEFENSE (results/figures/)
# ==============================================================================
def _apply_clean_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
    })


def plot_rating_distributions(
    ml_ratings: np.ndarray,
    amz5_ratings: np.ndarray,
    amz10_ratings: np.ndarray,
    amz15_ratings: np.ndarray,
    out_path: Path,
) -> Path:
    """Plot Rating Distribution (%) & Class Imbalance across MovieLens 100K vs. Amazon 5/10/15-Core."""
    _apply_clean_plot_style()
    stars = np.array([1, 2, 3, 4, 5], dtype=np.int32)

    def _pcts(arr: np.ndarray) -> np.ndarray:
        rounded = np.clip(np.rint(arr).astype(np.int32), 1, 5)
        cnts = np.array([np.sum(rounded == s) for s in stars], dtype=np.float64)
        return 100.0 * cnts / max(float(cnts.sum()), 1.0)

    p_ml = _pcts(ml_ratings)
    p_a5 = _pcts(amz5_ratings)
    p_a10 = _pcts(amz10_ratings)
    p_a15 = _pcts(amz15_ratings)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=240)

    # Panel A: Grouped Bar Chart across 1..5 Stars
    ax = axes[0]
    w = 0.19
    x = np.arange(len(stars), dtype=np.float64)
    ax.bar(x - 1.5 * w, p_ml, width=w, color="#64748B", label="MovieLens 100K (μ=3.53)")
    ax.bar(x - 0.5 * w, p_a5, width=w, color="#60A5FA", label="Amazon 5-Core (μ=4.13)")
    ax.bar(x + 0.5 * w, p_a10, width=w, color="#1D4ED8", label="Amazon 10-Core (μ=4.17)")
    ax.bar(x + 1.5 * w, p_a15, width=w, color="#0F766E", label="Amazon 15-Core (μ=4.27)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} ★" for s in stars])
    ax.set_ylabel("Percentage of Interactions (%)")
    ax.set_title("(A) Rating Distribution: Symmetric MovieLens vs. J-Shaped Amazon")
    ax.set_ylim(0, 72)
    ax.grid(axis="y")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    for idx_s, val in enumerate(p_a10):
        ax.text(x[idx_s] + 0.5 * w, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#1E3A8A", fontweight="bold")

    # Panel B: Binary Relevance Class Balance (Rating >= 4.0 vs < 4.0 — Classification I Slide 9)
    ax2 = axes[1]
    datasets = ["MovieLens\n100K", "Amazon\n5-Core", "Amazon\n10-Core", "Amazon\n15-Core"]
    pos_rates = [
        100.0 * float(np.mean(ml_ratings >= 4.0)),
        100.0 * float(np.mean(amz5_ratings >= 4.0)),
        100.0 * float(np.mean(amz10_ratings >= 4.0)),
        100.0 * float(np.mean(amz15_ratings >= 4.0)),
    ]
    neg_rates = [100.0 - p for p in pos_rates]
    bx = np.arange(len(datasets))
    ax2.bar(bx, pos_rates, width=0.48, color="#1D4ED8", label="Positive Class (Rating ≥ 4.0 → y = 1)")
    ax2.bar(bx, neg_rates, width=0.48, bottom=pos_rates, color="#F97316", label="Negative Class (Rating < 4.0 → y = 0)")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(datasets)
    ax2.set_ylabel("Class Share (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(B) Target Class Imbalance (Why Phase 4 Uses ROC-AUC)")
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    for i, (pr, nr) in enumerate(zip(pos_rates, neg_rates)):
        ax2.text(i, pr * 0.5, f"{pr:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        ax2.text(i, pr + nr * 0.5, f"{nr:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_long_tail_powerlaw(
    user_degrees: np.ndarray,
    item_degrees: np.ndarray,
    out_path: Path,
) -> Path:
    """Plot Log-Log Rank-Frequency Power-Law & Pareto Cumulative Curve on Amazon 10-Core."""
    _apply_clean_plot_style()
    u_sorted = np.sort(user_degrees)[::-1]
    i_sorted = np.sort(item_degrees)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=240)

    # Panel A: Log-Log Rank vs Interaction Count
    ax = axes[0]
    ax.loglog(np.arange(1, u_sorted.size + 1), u_sorted, color="#2563EB", lw=2.0, label=f"Users (N={u_sorted.size:,}, med={int(np.median(u_sorted))})")
    ax.loglog(np.arange(1, i_sorted.size + 1), i_sorted, color="#DC2626", lw=2.0, label=f"Items (M={i_sorted.size:,}, med={int(np.median(i_sorted))})")
    ax.set_xlabel("Entity Rank (log scale)")
    ax.set_ylabel("Number of Ratings / Degree (log scale)")
    ax.set_title("(A) Long-Tail Power-Law Degree Distribution (Amazon 10-Core)")
    ax.grid(True, which="both")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Pareto Cumulative Interaction Curve
    ax2 = axes[1]
    u_pct_entities = np.linspace(0, 100, u_sorted.size + 1)
    u_cum_share = np.concatenate([[0.0], 100.0 * np.cumsum(u_sorted) / float(u_sorted.sum())])
    i_pct_entities = np.linspace(0, 100, i_sorted.size + 1)
    i_cum_share = np.concatenate([[0.0], 100.0 * np.cumsum(i_sorted) / float(i_sorted.sum())])

    top20_item_share = float(np.interp(20.0, i_pct_entities, i_cum_share))
    top20_user_share = float(np.interp(20.0, u_pct_entities, u_cum_share))

    ax2.plot(i_pct_entities, i_cum_share, color="#DC2626", lw=2.2, label=f"Items (Top 20% → {top20_item_share:.1f}% ratings)")
    ax2.plot(u_pct_entities, u_cum_share, color="#2563EB", lw=2.2, label=f"Users (Top 20% → {top20_user_share:.1f}% ratings)")
    ax2.plot([0, 100], [0, 100], color="#64748B", ls=":", lw=1.3, label="Uniform Equality Line")
    ax2.axvline(20.0, color="#0F172A", ls="--", lw=1.0, alpha=0.7)
    ax2.scatter([20.0, 20.0], [top20_item_share, top20_user_share], color=["#DC2626", "#2563EB"], zorder=5)
    ax2.set_xlabel("Top % of Most Active Entities")
    ax2.set_ylabel("Cumulative % of Total Ratings")
    ax2.set_title("(B) Pareto Concentration & Long-Tail Sparsity Curve")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 102)
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_covariance_and_correlation_heatmaps(
    cov_mat: np.ndarray,
    corr_mat: np.ndarray,
    feature_names: list[str],
    out_path: Path,
) -> Path:
    """Plot Sample Covariance Matrix C (Slide 12) & Pearson Correlation Matrix (Slide 16)."""
    _apply_clean_plot_style()
    d = len(feature_names)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=240)

    # Panel A: Sample Covariance Matrix C (Note log/raw scale dominance by text_words variance!)
    ax1 = axes[0]
    # Use symmetric log-like display normalization while annotating exact C_jk values!
    sign_log_cov = np.sign(cov_mat) * np.log1p(np.abs(cov_mat))
    vmax_c = float(np.max(np.abs(sign_log_cov))) or 1.0
    im1 = ax1.imshow(sign_log_cov, cmap="RdBu_r", vmin=-vmax_c, vmax=vmax_c)
    ax1.set_xticks(range(d))
    ax1.set_yticks(range(d))
    ax1.set_xticklabels(feature_names, rotation=32, ha="right")
    ax1.set_yticklabels(feature_names)
    ax1.set_title("(A) Sample Covariance Matrix C (Slide 12: Scale-Sensitive!)")
    ax1.grid(False)
    for i in range(d):
        for j in range(d):
            val = cov_mat[i, j]
            txt = f"{val:.1f}" if abs(val) >= 10.0 else f"{val:.3f}"
            color = "white" if abs(sign_log_cov[i, j]) > 0.55 * vmax_c else "#0F172A"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=8.0, color=color, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="sign(C) · ln(1 + |C|)")

    # Panel B: Pearson Correlation Matrix cor(x, y) = cov(x, y) / (sigma_x * sigma_y) (Slide 16)
    ax2 = axes[1]
    im2 = ax2.imshow(corr_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax2.set_xticks(range(d))
    ax2.set_yticks(range(d))
    ax2.set_xticklabels(feature_names, rotation=32, ha="right")
    ax2.set_yticklabels(feature_names)
    ax2.set_title("(B) Pearson Correlation Matrix cor(x, y) ∈ [-1, 1] (Slide 16)")
    ax2.grid(False)
    for i in range(d):
        for j in range(d):
            val = corr_mat[i, j]
            color = "white" if abs(val) > 0.52 else "#0F172A"
            ax2.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8.5, color=color, fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Pearson r")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ==============================================================================
# 4. END-TO-END WBS-08 STATISTICAL EDA PIPELINE
# ==============================================================================
def run_eda_pipeline(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute all Slide 8–16 statistical moments, matrices & Long-Tail charts on Amazon & MovieLens."""
    config = cfg or load_config()
    root = get_project_root()
    paths = config["paths"]
    fig_dir = root / paths["figures_dir"]
    metrics_dir = root / paths["metrics_dir"]

    ml = load_movielens_100k(root / paths["movielens_raw"])
    amz5 = load_kcore_npz(root / paths["kcore_5_file"])
    amz10 = load_kcore_npz(root / paths["kcore_10_file"])
    amz15 = load_kcore_npz(root / paths["kcore_15_file"])

    n_u10, n_i10, n_r10 = [int(v) for v in amz10["meta_summary"][:3]]
    u_deg10 = np.bincount(amz10["user_idx"], minlength=n_u10)
    i_deg10 = np.bincount(amz10["item_idx"], minlength=n_i10)

    X_items10, feat_names = build_item_quantitative_feature_matrix(amz10)
    cov_10 = compute_covariance_matrix(X_items10, ddof=1)
    corr_10 = compute_correlation_matrix(X_items10)

    # Identify top positive & negative correlated feature pairs (Slide 6 & 11)
    pair_correlations: list[dict[str, Any]] = []
    for i in range(len(feat_names)):
        for j in range(i + 1, len(feat_names)):
            pair_correlations.append({
                "feature_a": feat_names[i],
                "feature_b": feat_names[j],
                "covariance": round(float(cov_10[i, j]), 5),
                "pearson_r": round(float(corr_10[i, j]), 4),
            })
    pair_correlations.sort(key=lambda d: abs(d["pearson_r"]), reverse=True)

    fig1 = plot_rating_distributions(
        ml["ratings"], amz5["rating"], amz10["rating"], amz15["rating"],
        fig_dir / "wbs08_rating_distribution_comparison.png",
    )
    fig2 = plot_long_tail_powerlaw(
        u_deg10, i_deg10,
        fig_dir / "wbs08_long_tail_powerlaw.png",
    )
    fig3 = plot_covariance_and_correlation_heatmaps(
        cov_10, corr_10, feat_names,
        fig_dir / "wbs08_covariance_correlation_heatmap.png",
    )

    valid_prices10 = amz10["item_prices"][np.isfinite(amz10["item_prices"])]

    summary = {
        "rating_moments": {
            "movielens_100k": compute_descriptive_stats(ml["ratings"]),
            "amazon_5core": compute_descriptive_stats(amz5["rating"]),
            "amazon_10core": compute_descriptive_stats(amz10["rating"]),
            "amazon_15core": compute_descriptive_stats(amz15["rating"]),
        },
        "amazon_10core_positive_class_pct": round(100.0 * float(np.mean(amz10["rating"] >= 4.0)), 2),
        "amazon_10core_price_usd_stats": compute_descriptive_stats(valid_prices10),
        "amazon_10core_long_tail": {
            "users": compute_long_tail_metrics(u_deg10),
            "items": compute_long_tail_metrics(i_deg10),
        },
        "item_feature_names": feat_names,
        "item_feature_variances_diag_C": {
            name: round(float(cov_10[idx, idx]), 5) for idx, name in enumerate(feat_names)
        },
        "sample_covariance_matrix": np.round(cov_10, 5).tolist(),
        "pearson_correlation_matrix": np.round(corr_10, 4).tolist(),
        "top_correlated_feature_pairs": pair_correlations[:6],
        "figures_generated": [str(fig1), str(fig2), str(fig3)],
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_json = metrics_dir / "wbs08_eda_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_eda_pipeline()
    print(json.dumps(res, indent=2, ensure_ascii=False))
