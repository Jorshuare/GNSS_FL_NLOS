"""Stage 1 — RINEX -> single-point position + per-satellite raw table (RTKLIB via pyrtklib).

Reads a RINEX observation + broadcast navigation file, runs RTKLIB single-point positioning
(``pntpos``) one epoch at a time, and returns two tables:

- **position** (one row per epoch): time, lat/lon/height, ECEF, satellite count, PDOP, status.
- **per-satellite** (one row per epoch x observed satellite): elevation, azimuth, pseudorange,
  Doppler, C/N0, pseudorange residual, and whether RTKLIB used the satellite in the solution.

The per-satellite table is the raw material Stage 2 turns into model-ready features. Engine choice
and rationale: see ADR-0003 and docs/DATA_PIPELINE.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyrtklib as prl

_SYS = {
    "gps": prl.SYS_GPS,
    "glonass": prl.SYS_GLO,
    "galileo": prl.SYS_GAL,
    "qzss": prl.SYS_QZS,
    "beidou": prl.SYS_CMP,
    "sbas": prl.SYS_SBS,
}


def _navsys_mask(constellations: list[str]) -> int:
    mask = 0
    for c in constellations:
        mask |= _SYS[c.lower()]
    return mask


def _sat_id(sat: int) -> str:
    """RTKLIB internal satellite number -> RINEX id, e.g. 'G01', 'R05', 'E11', 'C08'."""
    buf = prl.Arr1Dchar(8)
    prl.satno2id(sat, buf)
    return str(buf[0]).strip()  # pyrtklib char buffer -> the whole C string, e.g. 'C07'


def _pdop(az_rad: np.ndarray, el_rad: np.ndarray) -> float:
    """PDOP from the line-of-sight geometry of the satellites used in the solution."""
    if len(el_rad) < 4:
        return np.nan
    e = np.column_stack(
        [
            np.cos(el_rad) * np.sin(az_rad),
            np.cos(el_rad) * np.cos(az_rad),
            np.sin(el_rad),
            np.ones_like(el_rad),
        ]
    )
    try:
        q = np.linalg.inv(e.T @ e)
    except np.linalg.LinAlgError:
        return np.nan
    return float(np.sqrt(q[0, 0] + q[1, 1] + q[2, 2]))


def solve_sequence(
    obs_path: str,
    nav_path: str,
    constellations: list[str],
    elevation_mask_deg: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process one RINEX sequence. Returns (position_df, satellite_df)."""
    obs, nav, sta = prl.obs_t(), prl.nav_t(), prl.sta_t()
    if prl.readrnx(obs_path, 1, "", obs, nav, sta) <= 0:
        raise RuntimeError(f"failed to read observations: {obs_path}")
    prl.readrnx(nav_path, 1, "", obs, nav, sta)
    prl.sortobs(obs)
    prl.uniqnav(nav)

    opt = prl.prcopt_default
    opt.mode = prl.PMODE_SINGLE
    opt.navsys = _navsys_mask(constellations)
    opt.elmin = float(elevation_mask_deg) * prl.D2R

    pos_rows: list[dict] = []
    sat_rows: list[dict] = []
    i = 0
    while i < obs.n:
        n = 1
        while i + n < obs.n and prl.timediff(obs.data[i + n].time, obs.data[i].time) == 0.0:
            n += 1

        sol = prl.sol_t()
        azel = prl.Arr1Ddouble(2 * prl.MAXSAT)
        ssat = prl.Arr1Dssat_t(prl.MAXSAT)
        msg = prl.Arr1Dchar(256)
        stat = prl.pntpos(obs.data[i], n, nav, opt, sol, azel, ssat[0], msg)

        if stat and sol.stat != 0:
            t = sol.time.time + sol.time.sec
            pos = prl.Arr1Ddouble(3)
            prl.ecef2pos(sol.rr, pos)

            el_mask = float(opt.elmin)
            geom_az, geom_el = [], []
            for k in range(i, i + n):
                o = obs.data[k]
                s = ssat[o.sat - 1]
                el = float(s.azel[1])
                az = float(s.azel[0])
                # Require computed geometry (ephemeris available -> non-zero elevation).
                if el <= 0.0:
                    continue
                # Pick the first frequency carrying a valid pseudorange (constellations put
                # their primary signal on different slots).
                j = next((f for f in range(prl.NFREQ) if o.P[f] > 0.0), None)
                if j is None:
                    continue
                cn0 = float(o.SNR[j]) * 0.001
                if cn0 <= 0.0:
                    continue

                sat_id = _sat_id(o.sat)
                if el >= el_mask:  # geometry above the elevation mask -> PDOP
                    geom_az.append(az)
                    geom_el.append(el)
                sat_rows.append(
                    dict(
                        gps_time=t,
                        sat_id=sat_id,
                        system=sat_id[0],
                        elevation_deg=el * prl.R2D,
                        azimuth_deg=(az * prl.R2D) % 360.0,
                        pseudorange_m=float(o.P[j]),
                        doppler_hz=float(o.D[j]),
                        cn0_dbhz=cn0,
                        # RTKLIB stores the SPP residual at index 0, but only for satellites it
                        # ACCEPTED (vs=1). Excluded sats (often NLOS) get no residual -> NaN, not 0.
                        # A complete residual for every satellite is computed in Stage 3 against the
                        # ground-truth position (reference-residual method, see DATA_PIPELINE.md).
                        residual_m=(float(s.resp[0]) if s.vs else float("nan")),
                        freq=j,
                        valid=int(s.vs),
                    )
                )

            pos_rows.append(
                dict(
                    gps_time=t,
                    lat_deg=pos[0] * prl.R2D,
                    lon_deg=pos[1] * prl.R2D,
                    height_m=pos[2],
                    x=sol.rr[0],
                    y=sol.rr[1],
                    z=sol.rr[2],
                    n_sats=sol.ns,
                    pdop=_pdop(np.array(geom_az), np.array(geom_el)),
                    sol_stat=sol.stat,
                )
            )
        i += n

    return pd.DataFrame(pos_rows), pd.DataFrame(sat_rows)
