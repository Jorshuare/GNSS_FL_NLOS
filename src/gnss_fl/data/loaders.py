"""Load a client/holdout dataset and align it to the feature contract (Phase B1).

Responsibilities (single): read the raw processed file, rename columns to the canonical
``schema.FEATURES`` names, validate dtypes and the two-value label, and return a clean
frame. No splitting, no scaling, no statistics here.
"""

from __future__ import annotations

from omegaconf import DictConfig


def load_dataset(cfg: DictConfig, data_dir: str):
    """Return an aligned, validated DataFrame for one dataset config.

    Validates: nine features present (post-rename), all numeric, label has exactly the
    two values in :mod:`gnss_fl.data.schema`. Raises on any contract violation.
    """
    raise NotImplementedError("Phase B1")
