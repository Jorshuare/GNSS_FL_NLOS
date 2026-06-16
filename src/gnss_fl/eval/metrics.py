"""Classification metrics (Phase B4+). Macro-F1 is primary under NLOS imbalance.

Pure functions over (y_true, y_pred / y_prob); no I/O, no global state.
"""

from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    raise NotImplementedError("Phase B4")


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    raise NotImplementedError("Phase B4")
