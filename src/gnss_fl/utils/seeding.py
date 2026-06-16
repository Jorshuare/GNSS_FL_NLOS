"""Determinism: seed Python, NumPy, and Torch; enable deterministic ops (Phase B0+).

Called once at the start of every run so the same seed reproduces the same result.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed all RNGs and request deterministic backend behaviour."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    # torch seeding + deterministic flags added in Phase B0 (kept here to avoid a hard
    # torch import at module load for lint/CI on machines without a built extension).
    raise NotImplementedError("Phase B0: add torch.manual_seed + deterministic flags")
