# Hybrid Collaborative Filtering via Dimensionality Reduction, Clustering, and Bi-Clustering for Sparse E-Commerce Recommendation

> **Final Project — Data Mining and Machine Learning II (USTH)**  
> **Instructor:** Dr. Nhat-Quang Doan  
> **Project Track:** Project #4 — Recommender Systems  

---

## 1. Overview & Motivation

Modern e-commerce recommendation engines operate on ultra-sparse interaction matrices (>99.9% missing entries), exposing three fundamental bottlenecks in traditional neighborhood Collaborative Filtering (CF): **Data Sparsity**, **Scalability ($O(N^2 M)$ online search)**, and **Cold-Start**.

Grounded in two foundational CF surveys — **Su & Khoshgoftaar (2009)** and **Chen et al. (IEEE Access, 2018, `#8506344`)** — and mapped across the entire **USTH Data Mining & Machine Learning II** curriculum, this repository implements a 4-stage KDD recommendation pipeline on the **Amazon Product Reviews (`Cell Phones and Accessories`)** benchmark:

1. **Stage 1 — Data Preparation, Iterative K-Core Cleaning & Baseline CF:** Cleans raw interaction & product metadata, applies `5-core`, `10-core`, and `15-core` graph filtering, conducts statistical EDA, extracts normalized TF-IDF/metadata vectors, and benchmarks Memory-based User/Item-KNN (`Cosine` vs. `Pearson`).
2. **Stage 2 — Dimensionality Reduction & Latent Factor CF:** Contrasts standard PCA ($O(d^2)$ covariance bottleneck when $d \sim 10^4$) against **Truncated SVD** ($X \approx U_p \Sigma_p V_p^T$), selects $p$ covering **80–90% explained variance**, visualizes 2D/3D latent spaces, and exports compact User/Item embeddings.
3. **Stage 3 — 1-Way Topological/Centroid Clustering & 2-Way Bi-Clustering CF:**
   - *1-Way Clustering (on Original vs. SVD space):* Benchmarks **K-Means / K-Means++**, **AHC**, **DBSCAN** (outlier/noise filtering), and **2D Self-Organizing Maps (SOM)** across 6 internal & external validation indices (**Quantization Error, Davies-Bouldin, Dunn Index, NMI, Rand Index, Jaccard Index**), accelerating intra-cluster CF.
   - *2-Way Bi-Clustering:* Applies **Spectral Bi-Clustering** and **Co-Clustering CF** to simultaneously group rows (`Users`) $\times$ columns (`Items`) into dense local preference blocks.
4. **Stage 4 — Feature Selection & Hybrid Cold-Start Classification:** Fuses collaborative latent/cluster/bicluster signals with product side-features, applies **Variance Threshold**, **Lasso (L1)**, and **Random Forest Importance (Gini / Information Gain)**, and benchmarks **KNN**, **SVM (`Linear`, `Polynomial`, `RBF`)**, **Decision Tree**, and **Random Forest (`K = 100` trees)** via **5-Fold Cross-Validation** on both standard and **Cold-Start ($\le 3$ ratings)** subsets.

---

## 2. Repository Structure (KDD Pipeline Architecture)

```text
Recommender-Systems/
├── config.yaml                 # Single source of truth: random_state=42, 80/20 split, 5-Fold CV, hyperparameter grids
├── requirements.txt            # Reproducible Python dependencies
├── data/
│   ├── raw/                    # Raw Amazon Cell Phones & Accessories JSON.gz + MovieLens 100K (git-ignored)
│   ├── processed/              # Cleaned K-core parquets, frozen train/test/cold-start splits, scaled side features
│   └── embeddings/             # SVD embeddings (.npz), 1-way cluster labels, 2-way bicluster features
├── src/
│   ├── config_loader.py        # Loads config.yaml & locks global seeds (Python, Hash, NumPy)
│   ├── protocol.py             # Unified Experimental Protocol: RuntimeTimer + all Lecture Evaluation Metrics + CSV loggers
│   ├── data_loader.py          # Canonical split paths & CSR sparse matrix builder
│   ├── data_kcore.py           # [Trung Dũng] Raw cleaning, K-core filtering, Statistical EDA & Feature Scaling
│   ├── memory_cf.py            # [Trung Dũng] User-based & Item-based KNN-CF (Cosine vs. Pearson)
│   ├── svd_pca_cf.py           # [Minh Hoàng] PCA vs. Truncated SVD, 80–90% variance curve, 2D/3D plots & SVD-CF
│   ├── clustering_som_cf.py    # [Khải Điệp] K-Means++, DBSCAN, AHC, 2D SOM (U-Matrix) & 1-Way Cluster-CF
│   ├── biclustering_cf.py      # [Tiệp - Leader] Spectral Bi-Clustering, Checkerboard heatmap & Co-Clustering CF
│   └── hybrid_classifier.py    # [Thế Anh] Feature Selection + Hybrid KNN / SVM / DT / RF (K=100) for Cold-Start
├── notebooks/                  # Exploratory notebooks & visualization drafts
├── results/
│   ├── figures/                # High-resolution plots for Report & Defense Slides
│   └── metrics/                # Standardized CSV outputs mapping 1:1 to Google Sheets Benchmark Tables
├── report/                     # Final Report & Presentation Slides
└── tests/
    └── test_protocol_smoke.py  # Automated verification of config, seed lock, and lecture metric equations
```

---

## 3. Team Ownership & Git Workflow (5 Members)

| Member | Role | Git Branch | Owned Modules | Primary WBS Tasks |
| :--- | :--- | :--- | :--- | :--- |
| **Tiệp (Leader)** | System Architect & 2-Way Bi-Clustering Lead | `feat/tiep-bicluster` | `src/protocol.py`, `src/data_loader.py`, `src/biclustering_cf.py` | `WBS-01`, `WBS-10`, `WBS-22..25`, `WBS-35` |
| **Trung Dũng** | Data Engineering, K-Core & Memory-CF Lead | `feat/dung-data` | `src/data_kcore.py`, `src/memory_cf.py` | `WBS-02`, `WBS-06..09`, `WBS-11`, `WBS-31` |
| **Minh Hoàng** | Dimensionality Reduction (PCA & SVD) Lead | `feat/hoang-svd` | `src/svd_pca_cf.py` | `WBS-03`, `WBS-12..16`, `WBS-32` |
| **Khải Điệp** | 1-Way Clustering & Topological SOM Lead | `feat/diep-clustering` | `src/clustering_som_cf.py` | `WBS-04`, `WBS-17..21`, `WBS-33` |
| **Thế Anh** | Feature Selection, Hybrid Cold-Start & Complexity Lead | `feat/theanh-hybrid` | `src/hybrid_classifier.py` | `WBS-05`, `WBS-26..30`, `WBS-34` |

---

## 4. Frozen Experimental Protocol & Data Contracts (`WBS-01`)

To guarantee **100% fair comparison** across all models in the final report, every member MUST follow four rules:

1. **Global Seed & Config:** Always load parameters via `cfg = load_config()` from `src.config_loader` (automatically locks `random_state = 42`). Never hardcode file paths or random seeds.
2. **Identical Train / Test / Cold-Start Splits:** Never re-split the dataset inside individual model scripts. Always read the frozen files generated in `WBS-10`:
   - `data/processed/train_ratings.parquet` (**80% training interactions**)
   - `data/processed/test_ratings.parquet` (**20% standard test interactions**)
   - `data/processed/cold_start_test.parquet` (**Cold-Start subset: interactions involving users/items with $\le 3$ training ratings**)
3. **Unified Metrics & Wall-Clock Runtime Logging:** Always measure training and inference time with `RuntimeTimer` and evaluate via `src.protocol`:
   - Rating prediction: `evaluate_rating_predictions(y_true, y_pred)` $\rightarrow$ `RMSE`, `MAE`.
   - Clustering quality: `evaluate_clustering(X, cluster_labels, true_labels)` $\rightarrow$ `Quantization Error`, `Davies-Bouldin`, `Dunn Index`, `NMI`, `Rand Index`, `Jaccard Index`.
   - Hybrid classification (`Rating >= 4.0` $\rightarrow$ `1`, `< 4.0` $\rightarrow$ `0`): `evaluate_binary_classification(y_true, y_score)` $\rightarrow$ `Accuracy`, `Error Rate`, `Precision`, `Recall`, `Confusion Matrix`, `ROC-AUC`.
4. **Branch & PR Hygiene:** Work on your assigned `feat/*` branch, run `python tests/test_protocol_smoke.py` before committing, and open a Pull Request to `main` (mark status as `Chờ Review` on the team's Google Sheet for Leader Tiệp to merge).

---

## 5. Quick Start

```powershell
# 1. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify Experimental Protocol & Metric Equations
python tests/test_protocol_smoke.py
```

---

## 6. Key References

1. X. Su and T. M. Khoshgoftaar, *"A Survey of Collaborative Filtering Techniques,"* Advances in Artificial Intelligence, vol. 2009, Article ID 421425, 2009.
2. R. Chen, Q. Hua, Y.-S. Chang, B. Wang, L. Zhang, and X. Kong, *"A Survey of Collaborative Filtering-Based Recommender Systems: From Traditional Methods to Hybrid Methods Based on Social Networks,"* IEEE Access, vol. 6, pp. 64301–64320, 2018 (`arnumber=8506344`).
3. N.-Q. Doan, *"Data Mining and Machine Learning II — Lecture Slides & Labworks,"* University of Science and Technology of Hanoi (USTH).
