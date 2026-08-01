# ADR-0003 — GNSS feature-extraction & labeling tooling

- **Status:** Accepted (2026-06-16); **engine revised 2026-06-17 → RTKLIB/`pyrtklib` primary** (below).
- **Context:** The uploaded data is raw RINEX/NMEA (UrbanNav HK + Tokyo) + a Kaggle competition set,
  with no extracted features and no NLOS labels (except the Kaggle train split). A raw→model-ready
  pipeline is required ([DATA_PIPELINE.md](../DATA_PIPELINE.md)). This ADR picks the engine.

## Decision (revised 2026-06-17)
- **Primary engine: RTKLIB via `pyrtklib` (IPNL-POLYU).** RTKLIB is the field standard, the UrbanNav
  data was generated with it (`RTKCONV demo5`), and `pyrtklib` is from the *same lab as UrbanNav* and
  built for ML feature extraction in urban canyons. It installs as a **prebuilt wheel** (no build
  friction on Mac/Kaggle) and exposes everything we need: `pntpos` single-point positioning, plus
  per-satellite `ssat` (elevation/azimuth, pseudorange residual, C/N0, validity). Verified on Python
  3.11 — produces correct HK positions (Stage 1).
- **Dropped: `gnss_lib_py` (Stanford NAV Lab).** Originally chosen for pure-Python convenience, but
  (a) it forbids Python ≥3.13 and its ephemeris loader fought our local nav file / wanted CDDIS
  downloads, and (b) RTKLIB is the more credible, data-matched choice. No longer a dependency.
- **Reference/QC:** the standalone `RTKLIB` binary (RTKCONV/RTKPLOT) for format conversion + visual QC.
- **Labeling:** reference-residual threshold (Sun et al. 2022) as the **consistent** labeler across
  HK + Tokyo; UrbanNav **skymask** as an independent cross-check on HK; 3D ray-tracing deferred.

## Why (vs. alternatives)
- **`gnss_lib_py`:** pure-Python and convenient, but Python-version limits + brittle local-ephemeris
  handling, and less authoritative than RTKLIB. Tried and dropped.
- **From-scratch ephemeris + WLS:** reinvents solved, error-prone problems; rejected.
- **`pyrtklib`** gives RTKLIB-grade results, matches how the data was made, installs without a build,
  and exposes per-satellite features directly — the best fit on credibility *and* convenience.

## Consequences
- **+** Field-standard, data-matched engine; per-satellite residual/el/az/C/N0 straight from RTKLIB.
- **+** Prebuilt wheel → same install on Mac and Kaggle; runs on Python 3.11/3.12.
- **− Known limitation:** RTKLIB only fills a pseudorange residual for satellites it *accepts*
  (`vs=1`); excluded satellites — often the NLOS ones — get no residual (recorded as NaN, not 0).
  A **complete residual for every satellite** is computed in Stage 3 against the ground-truth position
  (reference-residual method), which doubles as the NLOS label basis.
- **Risk:** label quality dominates result validity — mitigated by cross-checking the reference-residual
  labels against the HK skymask and reporting agreement (DATA_PIPELINE.md §3, §6).

## Revisit when
A 3D building model becomes available (enables ray-tracing labels), or RTK (with the UrbanNav base
station) is wanted for higher-quality residuals than single-point positioning.
