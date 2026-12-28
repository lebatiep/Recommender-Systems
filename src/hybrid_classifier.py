"""Module 4: Feature Selection & Hybrid Cold-Start Classification (KNN, SVM, DT, RF).

Owner: Thế Anh (WBS-26, WBS-27, WBS-28, WBS-29, WBS-30)
Slide Reference:
  - Chapter 2: Feature Extraction & Selection (Slides 13–31: Variance Filter, Lasso L1, RF Gini/IG)
  - Classification I & Lab I (Slides 13–19, 31–55: 5-Fold CV, KNN, SVM Kernels, Confusion Matrix, ROC-AUC)
  - Classification II & Lab II (Slides 2–24: Decision Tree Entropy/IG vs. Random Forest K=100, Theta(Kdn log n))
  - Survey Paper: Chen et al., IEEE Access #8506344 (2018) [Hybrid CF for Cold-Start]
"""

from __future__ import annotations

from typing import Any

from .config_loader import load_config


def run_hybrid_classification_pipeline(cfg: dict[str, Any] | None = None) -> None:
    """Entry point for Thế Anh's Feature Selection & Hybrid Cold-Start Classification experiments."""
    config = cfg or load_config()
    raise NotImplementedError(
        f"TODO (Thế Anh - WBS-26..30): Train KNN, SVM ({config['hybrid_classification']['svm_kernels']}), DT & RF (K=100)."
    )
