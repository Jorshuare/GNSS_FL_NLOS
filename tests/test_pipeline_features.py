"""Stage 2 feature-engineering tests — pure pandas, no GNSS engine or data files needed."""

import numpy as np
import pandas as pd

from gnss_fl.data.pipeline.features import compute_features
from gnss_fl.data.schema import FEATURES


def _toy_inputs():
    # Two satellites, three epochs 1 s apart.
    times = [1000.0, 1001.0, 1002.0]
    sat = pd.DataFrame(
        {
            "gps_time": times * 2,
            "sat_id": ["G01"] * 3 + ["E11"] * 3,
            "system": ["G"] * 3 + ["E"] * 3,
            "elevation_deg": [40, 41, 42, 10, 11, 12],
            "azimuth_deg": [100, 101, 102, 200, 201, 202],
            "pseudorange_m": [2.0e7, 2.0e7 + 500, 2.0e7 + 1000, 2.4e7, 2.4e7 - 300, 2.4e7 - 600],
            "doppler_hz": [-2600.0, -2600.0, -2600.0, 1500.0, 1500.0, 1500.0],
            "cn0_dbhz": [45, 46, 44, 25, 20, 22],
            "residual_m": [1.0, 1.5, 2.0, 30.0, 28.0, np.nan],
            "valid": [1, 1, 1, 1, 1, 0],
        }
    )
    pos = pd.DataFrame({"gps_time": times, "pdop": [1.5, 1.6, 1.7]})
    return sat, pos


def test_output_schema_and_shape():
    sat, pos = _toy_inputs()
    out = compute_features(sat, pos)
    assert list(out.columns) == ["gps_time", "sat_id", "system", *FEATURES]
    assert len(out) == len(sat)


def test_cn0_rate_and_first_epoch_nan():
    sat, pos = _toy_inputs()
    out = compute_features(sat, pos).sort_values(["sat_id", "gps_time"])
    g01 = out[out.sat_id == "G01"]
    # First epoch of a track has no rate; second epoch: (46-45)/1s = 1.0.
    assert np.isnan(g01.cn0_rate.iloc[0])
    assert g01.cn0_rate.iloc[1] == 1.0


def test_pdop_merged_by_epoch():
    sat, pos = _toy_inputs()
    out = compute_features(sat, pos)
    assert out.loc[out.gps_time == 1001.0, "pdop"].unique().tolist() == [1.6]
