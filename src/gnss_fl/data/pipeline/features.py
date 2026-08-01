"""Stage 2 — per-satellite raw table -> model-ready feature table (pure feature engineering).

Takes the Stage-1 ``.sat.csv`` (+ ``.pos.csv`` for PDOP) and produces the nine-feature table defined
in :mod:`gnss_fl.data.schema`. No GNSS engine here — just pandas over the Stage-1 outputs, so this
stage is fast, deterministic, and independently testable.

Derived features (computed per satellite track, time-ordered):
- ``cn0_rate``                     : d(C/N0)/dt
- ``pseudorange_std``              : moving std of the pseudorange residual over a window
- ``pseudorange_rate_consistency`` : |dP/dt + lambda * Doppler|  (0 for a clean LOS signal)
Carried through from Stage 1: cn0, elevation, azimuth, pseudorange_residual, doppler, pdop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gnss_fl.data.schema import FEATURES


def compute_features(
    sat_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    cn0_rate_max_gap_s: float = 5.0,
    pr_std_window: int = 5,
    l1_wavelength_m: float = 0.190293672798365,
) -> pd.DataFrame:
    """Return the model-ready feature table (9 features + identifiers), one row per (epoch, sat)."""
    df = sat_df.sort_values(["sat_id", "gps_time"]).copy()

    # Per-satellite-track derivatives (guard against differentiating across time gaps).
    g = df.groupby("sat_id", sort=False)
    dt = g["gps_time"].diff()
    ok = dt.notna() & (dt <= cn0_rate_max_gap_s) & (dt > 0)

    df["cn0_rate"] = np.where(ok, g["cn0_dbhz"].diff() / dt, np.nan)

    pr_rate = np.where(ok, g["pseudorange_m"].diff() / dt, np.nan)
    df["pseudorange_rate_consistency"] = np.abs(pr_rate + l1_wavelength_m * df["doppler_hz"])

    df["pseudorange_std"] = g["residual_m"].transform(
        lambda s: s.rolling(pr_std_window, min_periods=2).std()
    )

    # PDOP is per-epoch: join from the position solution.
    df = df.merge(pos_df[["gps_time", "pdop"]], on="gps_time", how="left")

    # Rename to the canonical feature-contract names.
    out = df.rename(
        columns={
            "cn0_dbhz": "cn0",
            "elevation_deg": "elevation",
            "azimuth_deg": "azimuth",
            "residual_m": "pseudorange_residual",
            "doppler_hz": "doppler",
        }
    )
    cols = ["gps_time", "sat_id", "system", *FEATURES]
    return out[cols].sort_values(["gps_time", "sat_id"]).reset_index(drop=True)
