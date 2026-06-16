"""Federated client structure: stratified splits, per-client scaling, global test set.

Leakage-safe by construction (Phase B2): normalisation parameters are fit on each
client's TRAIN split only and applied to its own train/test; the test sets are never
seen by ``fit``. The global test set is the concatenation of the per-client test sets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClientData:
    """One isolated federated client: scaled train/test arrays + fitted scaler params."""

    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray


def make_client(name: str, frame, test_size: float, stratify: bool, seed: int) -> ClientData:
    """Split one client's frame, fit the scaler on train only, apply to both. Phase B2."""
    raise NotImplementedError("Phase B2")


def make_global_test_set(clients: list[ClientData]):
    """Stack every client's (already-scaled) test split into one global test set."""
    raise NotImplementedError("Phase B2")
