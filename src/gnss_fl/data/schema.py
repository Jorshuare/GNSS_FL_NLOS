"""The data contract: the nine agreed features and the label polarity.

This is the single source of truth that every dataset must conform to after column
alignment (Phase B1). Invariant tests in ``tests/`` import these constants so a future
dataset swap that breaks the contract fails loudly.
"""

from __future__ import annotations

# Canonical post-alignment feature names, in fixed order. Per-dataset renaming
# (e.g. ``cn0`` vs ``CNO`` vs ``carrier_noise``) is applied in the loader.
FEATURES: tuple[str, ...] = (
    "cn0",
    "elevation",
    "azimuth",
    "pseudorange_residual",
    "doppler",
    "cn0_rate",
    "pseudorange_std",
    "pseudorange_rate_consistency",
    "pdop",
)

NUM_FEATURES: int = len(FEATURES)

# Label polarity — pinned so it cannot silently flip.
LABEL_COLUMN: str = "nlos"
LABEL_LOS: int = 0
LABEL_NLOS: int = 1
NUM_CLASSES: int = 2
