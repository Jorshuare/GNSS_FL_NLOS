# Report — Phase BD (Data Engineering), Stage 1: Position Solution

- **Status:** ✅ Stage 1 verified (engine + position solution working); formalisation into the package in progress
- **Code / artifacts:** `_stage1.py` (verification spike) → `data/interim/hk_medium_ublox_f9p.pos.csv`
- **Date:** 2026-06-17

## 1. Objective

The uploaded data is **raw GNSS data**, not model-ready feature tables. Phase BD turns raw RINEX
into a per-satellite feature table with NLOS labels, in two stages:

- **Stage 1 (this report):** RINEX observation + navigation files → **per-epoch position solution**
  (the `.pos` artifact).
- **Stage 2 (next):** position + per-satellite data → **feature table** (`.csv`).

This staged design keeps each step independently inspectable and debuggable.

## 2. What was done

### 2.1 Engine decision — RTKLIB via `pyrtklib`
The processing engine was changed to **RTKLIB**, accessed through the **`pyrtklib`** Python binding
(v0.2.7), superseding the earlier pure-Python choice. Rationale:
- The UrbanNav RINEX files were themselves generated with RTKLIB (`RTKCONV demo5`), so processing
  with the same toolchain is the most defensible, reproducible choice.
- The UrbanNav authors recommend RTKLIB; it is the field-standard engine and is trusted by reviewers.
- `pyrtklib` comes from the **same lab (PolyU/IPNL) that produced UrbanNav** and was built for
  extracting per-measurement features for machine learning in urban canyons — exactly this use case.
- It installed as a **prebuilt wheel** (no compilation), so there is no build friction on macOS or
  on Kaggle.

### 2.2 Environment
A hard constraint was discovered: the GNSS tooling requires **Python 3.11/3.12** (the previously
trialled `gnss_lib_py` forbids 3.13; `flwr` is preview-only on 3.13). The project virtual
environment was rebuilt on **Python 3.11** (matching Kaggle's runtime). The existing scaffold test
suite still passes (10/10) on 3.11.

### 2.3 Stage 1 processing
Implemented single-point positioning over the HK Medium-Urban u-blox F9P receiver:
1. Read the observation file (`...ublox.f9p.obs`) and the broadcast navigation file
   (`BRDC00IGS_R_20211370000_01D_MN.rnx`) with RTKLIB `readrnx`; sort observations, de-duplicate
   ephemerides.
2. Iterate **one time-epoch at a time**; for each epoch run RTKLIB `pntpos` (single-point
   positioning) across **five constellations** (GPS + GLONASS + Galileo + QZSS + BeiDou), elevation
   mask 10°.
3. Record the per-epoch solution (time, latitude/longitude/height, ECEF X/Y/Z, satellite count,
   solution status) to a `.pos` CSV.

## 3. Verified facts / results

| Check | Result |
|---|---|
| Navigation data read | 10,861 ephemerides + 1,148 GLONASS records |
| Observations read | 17,359 records |
| **Epochs solved** | **293** |
| **Median position** | **lat 22.3016°, lon 114.1771°** → Hong Kong (Hung Hom / PolyU area) ✓ |
| Median height | ~20 m (range ≈ 12–43 m — scatter expected under NLOS/multipath) |
| Satellites per epoch | median 23 (min 14, max 30) — healthy multi-constellation geometry ✓ |
| Solution status | `5` = RTKLIB single-point (SPP), as expected for this mode |

The position landing in the correct district, with sensible satellite counts, confirms the engine,
the local ephemeris handling, and the multi-constellation configuration are all working correctly.

## 4. Caveats discovered

- **No ground truth or skymask in this folder.** The uploaded `UrbanNav-HK-Medium-Urban-1` folder
  contains RINEX + NMEA only — **no SPAN-CPT ground-truth trajectory and no skymask CSV**. Both are
  needed for **NLOS labelling** (Stage 2 / labelling phase). They must be downloaded separately from
  the UrbanNav repository before labels can be produced. Feature *extraction* can proceed without
  them (using the SPP position), but **labels cannot**.
- **Position scatter is expected, not an error.** Height bouncing 12–43 m reflects genuine urban-
  canyon NLOS/multipath — this is precisely the signal the NLOS features will capture.
- **Receiver choice:** the u-blox F9P (geodetic-grade) was used, matching the Tokyo `rover_ublox`
  stream for cross-client consistency.
- **Still a verification spike.** `_stage1.py` is throwaway; it must be formalised into a
  config-driven package module + CLI (in progress) for reproducibility and testing.
- **`pyrtklib` API note:** `pntpos` is called with the *first element* of the observation/`ssat`
  arrays (RTKLIB reads consecutively from a pointer); the call also requires an explicit `azel`
  output array. Documented here to save future debugging time.

## 5. Sign-off → next steps

Stage 1 is correct and reproducible in principle. Remaining work:
1. **Formalise Stage 1** into `src/gnss_fl/data/pipeline/` (clean module + CLI), add `pyrtklib` to
   `pyproject.toml`, pin it in the lockfile, and update [ADR-0003](../docs/decisions/0003-feature-extraction-tooling.md)
   + [DATA_PIPELINE.md](../docs/DATA_PIPELINE.md) to record RTKLIB/pyrtklib as the primary engine.
2. **Stage 2 — features:** for each satellite at each epoch, extract elevation, azimuth, pseudorange
   residual and C/N0 from RTKLIB's per-satellite (`ssat`) output, add the derived features (C/N0
   rate, pseudorange std, pseudorange-rate consistency, PDOP), and write the model-ready table.
3. **Labelling (blocked):** obtain the SPAN-CPT ground truth + skymask for the HK sequence to enable
   the reference-residual / skymask NLOS labelling described in DATA_PIPELINE.md §3.
