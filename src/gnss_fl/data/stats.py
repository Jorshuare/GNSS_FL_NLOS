"""Dataset characterisation for Phase B1: NLOS ratios and KS heterogeneity matrix.

KS is computed on RAW, unscaled features (scaling before KS would collapse it toward 0).
"""

from __future__ import annotations

import pandas as pd


def nlos_ratio_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-dataset LOS vs NLOS percentages → Table 1 input."""
    raise NotImplementedError("Phase B1")


def ks_heterogeneity_matrix(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pairwise Kolmogorov-Smirnov statistic between clients (0=identical, 1=disjoint)."""
    raise NotImplementedError("Phase B1")
