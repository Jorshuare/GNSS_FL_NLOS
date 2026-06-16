"""Statistical evaluation across seeds (Phase B6).

mean +/- std and 95% CI over seeds; paired comparison FCNN vs FT-Transformer via
Wilcoxon signed-rank (no normality assumption at small n), with paired t-test secondary,
plus effect size. Never tune against the test metric.
"""

from __future__ import annotations

import numpy as np


def mean_std_ci(values: np.ndarray, confidence: float = 0.95) -> dict:
    """Return mean, std, and a CI for a set of per-seed scores."""
    raise NotImplementedError("Phase B6")


def paired_comparison(scores_a: np.ndarray, scores_b: np.ndarray) -> dict:
    """Wilcoxon signed-rank (primary) + paired t-test + effect size for two methods."""
    raise NotImplementedError("Phase B6")
