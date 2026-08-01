# GNSS-FL — Data Engineering Pipeline (Raw → Features → Labels → Model-Ready)

**Status:** design (Phase B-data). No pipeline code yet — this is the researched plan.
**Why this exists:** the uploaded data (UrbanNav HK + Tokyo, and the Kaggle "Xu" set) is **not**
model-ready. It is raw RINEX/NMEA + ground-truth trajectories, with **no extracted features** and
**no NLOS labels** (except the Kaggle *train* split). The original project plan assumed processed
feature tables; this document specifies how to actually produce them, grounded in the GNSS-ML
literature and the available open-source tooling.

> Companion to [ARCHITECTURE.md](ARCHITECTURE.md) (software design) and [CLAUDE.md](../CLAUDE.md)
> (experiment method). Tooling choice recorded in [ADR-0003](decisions/0003-feature-extraction-tooling.md).

---

## 0. Current state vs. target state

| | Now (uploaded) | Target (model-ready, per client) |
|---|---|---|
| **HK (UrbanNav)** | RINEX `.obs`/`.nav`, NMEA, SPAN-CPT ground truth; **skymask CSV** available for urban seqs | `hong_kong.parquet`: one row per (epoch, satellite), 9 features + `nlos` label |
| **Tokyo (UrbanNav)** | RINEX `.obs`/`.nav`, IMU, Applanix ground truth; **no skymask** | `tokyo.parquet`: same schema |
| **Xu (Kaggle GNSS LOS/NLOS Classification)** | train **labelled**, test **unlabelled**; feature-level (to confirm) | `xu.parquet`: aligned to the 9-feature schema, labelled rows only |

The pipeline's job: **raw observables → satellite geometry → position/residuals → derived features →
LOS/NLOS labels → QC'd per-client tables**, with one code path applied identically to every client.

---

## 1. The feature contract (what "model-ready" means)

The nine features (from the reproduced Xu et al. work and corroborated by the NLOS-ML literature —
Sun et al. 2022; Xu et al. 2020; multi-frequency NLOS detector, Frontiers 2023). For each, how it is
computed from raw data:

| # | Feature (canonical name) | Source / computation |
|---|---|---|
| 1 | `cn0` — C/N₀ (signal strength) | Directly from RINEX `S` observable (e.g. `S1C`) |
| 2 | `elevation` | Satellite position (from `.nav` ephemeris) + receiver position → elevation angle |
| 3 | `azimuth` | Same geometry → azimuth angle |
| 4 | `pseudorange_residual` | Measured pseudorange − predicted range from a WLS position solution (per epoch) |
| 5 | `doppler` | RINEX `D` observable |
| 6 | `cn0_rate` | Time derivative of `cn0` over consecutive epochs (per satellite track) |
| 7 | `pseudorange_std` | Moving standard deviation of pseudorange (or of residual) over a window |
| 8 | `pseudorange_rate_consistency` | Difference between pseudorange-derived range rate and Doppler-derived range rate |
| 9 | `pdop` | Position dilution of precision from the epoch's satellite geometry |
| — | `nlos` (label) | 0 = LOS, 1 = NLOS (see §3) |

> Literature note: the core SVM studies use 5 features (SNR/C/N₀, elevation, normalized pseudorange
> residual, pseudorange-rate consistency, SNR fluctuation = moving std). Our 9-feature set is a
> superset — every one is computable from RINEX `.obs` + `.nav` + a position solution, so the set is
> *feasible* from what we have. Any feature missing for a given client is **dropped and documented**,
> never zero-filled (per CLAUDE.md).

---

## 2. Tooling (researched; decision in ADR-0003)

| Tool | Role | Notes |
|---|---|---|
| **gnss_lib_py** (Stanford NAV Lab) | **Primary engine** | Pure-Python; loads RINEX obs+nav (via `georinex`); `NavData` exposes `raw_pr_m`, `carrier_phase`, `raw_doppler_hz`, `cn0_dbhz`; `add_sv_states` computes satellite positions; helpers add **elevation/azimuth**; `solve_wls` gives a WLS position → residuals. Cross-platform (Mac + Kaggle), pip-installable, reproducible. |
| **pyrtklib** (IPNL-POLYU) | **Reference / cross-check** | Full RTKLIB via Python binding, from the *same lab as UrbanNav*. Authoritative SPP/RTK positioning and pseudorange residuals. Heavier (C++ build). Use to validate gnss_lib_py residuals and as a fallback. |
| **georinex** | RINEX parsing | Underlies gnss_lib_py; direct use if we need raw obs/nav frames. |
| **RTKLIB (`RTKCONV`/`RTKPLOT`)** | Utility | Format conversion + visual sanity-checking of solutions. |

> **Decision (ADR-0003):** **gnss_lib_py is the primary feature-extraction engine**; pyrtklib/RTKLIB
> is the reference for the position solution + residuals. Rationale: Python-native, cross-platform,
> low build-friction, reproducible, and directly exposes the observables + satellite geometry we need.
> Rejected "RTKLIB-only" (C build friction on Mac/Kaggle, harder to make reproducible) and
> "from-scratch ephemeris/WLS" (error-prone reinvention of solved problems).

---

## 3. Labeling strategy — the crux

NLOS labels are the hardest, most error-prone part and the biggest threat to result validity. Three
methods exist; the **key requirement is label consistency across clients** so the federated
comparison is not confounded by differing label provenance.

| Method | Needs | Pros | Cons |
|---|---|---|---|
| **A. Reference-residual threshold** (Sun et al. 2022) | Ground-truth position only | Works for **every** UrbanNav client (HK *and* Tokyo); no 3D model; one consistent rule | Threshold choice (e.g. >10–15 m residual → NLOS) is a tunable; sensitive to clock/atmo handling |
| **B. Skymask** (UrbanNav-native) | Ground truth + **skymask CSV** | Geometric, intuitive, UrbanNav provides skymasks for HK urban seqs | **Not available for Tokyo**; HK-only → inconsistent across clients if used alone |
| **C. 3D ray-tracing** | 3D building model | Most physically accurate | Heaviest; no model shipped; defer to full paper |

> **Recommended labeling design.**
> - **Primary, consistent labeler = Method A (reference-residual)** applied identically to **HK and
>   Tokyo** (both have high-grade ground truth). This gives one label definition across UrbanNav
>   clients — the methodologically clean choice for a fair FL comparison.
> - **Method B (skymask) = independent cross-check on HK** — compare skymask labels vs residual
>   labels on the HK urban sequences to *quantify label quality* (agreement %, confusion). Report it;
>   it strengthens the methodology section.
> - **Method C = future work** (full paper, if a 3D model is obtained).
> - **Xu/Kaggle client:** labels are the competition's (train split only). This is a **third label
>   provenance** — disclose it. The unlabelled **test split is unusable** for supervised
>   training/evaluation (no ground truth); use only the labelled train and do our own stratified
>   split inside it.

**Threshold calibration (Method A):** pick the residual threshold by validating against HK skymask
labels (Method B), then hold it fixed for Tokyo. Document the chosen value; report sensitivity.

---

## 4. Pipeline stages (raw → model-ready)

One module per stage under `src/gnss_fl/data/pipeline/`, each independently testable. Runs offline
(produces the `data/processed/*.parquet` that the existing data audit / FL phases consume).

1. **Parse** — RINEX `.obs` + `.nav` → tidy per-(epoch, satellite) observables (pseudorange,
   carrier phase, Doppler, C/N₀), multi-constellation. *(gnss_lib_py / georinex)*
2. **Satellite states & geometry** — ephemeris → SV ECEF positions; with receiver position →
   **elevation, azimuth**. *(gnss_lib_py `add_sv_states` + el/az)*
3. **Position & residuals** — WLS SPP per epoch → **pseudorange residuals**, **PDOP**.
   *(gnss_lib_py `solve_wls`; cross-check pyrtklib)*
4. **Derived features** — **C/N₀ rate**, **pseudorange std** (moving window), **pseudorange-rate
   consistency** (pseudorange rate vs Doppler rate), per satellite track. *(our code)*
5. **Labeling** — Method A (+ B cross-check on HK) → `nlos` ∈ {0,1} per observation. *(our code)*
6. **Assemble + QC** — join into the 9-feature table; attach metadata (constellation, sat id, epoch,
   client); **drop rows with missing measurements** (no zero-fill); QC report (value ranges, NLOS
   ratio, per-constellation counts, dropped-row accounting).
7. **Persist + version** — write `data/processed/<client>.parquet`; update `data/manifest.yaml`
   (SHA-256, row counts, provenance, **label method per client**). Hand off to the data-audit phase.

**Reproducibility:** the pipeline is config-driven (a `configs/pipeline/` group — paths, window
sizes, residual threshold), seeded, and writes a run manifest. Re-running raw→processed is one
command and is hashed so downstream phases fail loudly if inputs change.

---

## 5. Per-dataset plan & decisions

- **HK:** use UrbanNav **Medium / Deep / Harsh Urban** sequences (they have skymasks and are the
  right urban-canyon NLOS regime). **Drop the `tunnel` sequence** — tunnels cause signal *outage*,
  not the reflection NLOS this task targets; it would pollute the label distribution. *(You uploaded
  the tunnel set; we likely need the urban sequences instead — see §7 actions.)*
- **Tokyo:** Odaiba + Shinjuku; label via Method A (no skymask available).
- **Xu/Kaggle:** confirm whether it is feature-level or raw, and confirm the **license** permits
  research use + redistribution of derived features. Align its columns to the 9-feature schema in the
  data-audit phase; use labelled rows only.

> **Heterogeneity caveat:** UrbanNav HK and Tokyo are both PolyU/Hsu datasets with the same
> receivers — they may be *less* heterogeneous than the plan's assumed KS ≈ 0.4–0.7. The Kaggle/Xu
> client adds genuine cross-source heterogeneity. The KS matrix (data-audit phase) will measure this;
> if HK vs Tokyo KS is low, the Xu client (and later GREAT) carry the non-IID argument.

---

## 6. Risks specific to data engineering

| Risk | Impact | Mitigation |
|---|---|---|
| **Label noise** (wrong NLOS labels) propagates to every result | High | Consistent Method A; cross-check vs HK skymask; report agreement; sensitivity to threshold |
| **Inconsistent labels across clients** confound the FL comparison | High | One labeler (Method A) for HK+Tokyo; disclose Xu's separate provenance |
| **Residual quality** depends on clock/atmo/position-solution correctness | Med | Use gnss_lib_py WLS; validate residuals against pyrtklib/RTKLIB |
| **Multi-constellation / multi-frequency bookkeeping** errors | Med | Tidy per-(epoch, sat, signal) schema; unit tests on parsing |
| **Tunnel sequence mislabels the NLOS regime** | Med | Exclude tunnel; use urban-canyon sequences |
| **Kaggle license** forbids reuse/redistribution | Med | Verify terms before using; if blocked, drop the Xu client or replace |
| **Scope/time** — this is a substantial sub-project | Med | Treat as its own phase with its own exit gate; start with ONE client end-to-end before scaling |

---

## 7. Immediate actions (before pipeline coding)

1. **Confirm HK sequences:** obtain UrbanNav **Medium/Deep/Harsh Urban** RINEX + **skymask CSVs**
   (the uploaded `tunnel` set is the wrong regime for NLOS detection).
2. **Confirm Xu/Kaggle data:** is it feature-level or raw? What is the **license**? (Determines
   whether it aligns directly or needs the full pipeline, and whether it is usable at all.)
3. **Confirm ground truth availability** for each chosen sequence (needed for Method A labeling).
4. Then: add `gnss_lib_py` (+ optionally `pyrtklib`) to deps and verify install; build the pipeline
   **one client end-to-end first** (HK Medium Urban), validate labels against the skymask, then scale.

---

## 8. Where this sits in the project plan

A new phase precedes the experiment phases. Proposed renumbering (content unchanged downstream):

| Phase | Name |
|---|---|
| B0 | Environment & Setup (GitHub, Kaggle, Flower install) |
| **BD** | **Data Engineering — raw → features → labels (this document)** |
| B1 | Data Audit & Characterisation (now consumes the pipeline's output) |
| B2 | Federated Client Structure |
| B3–B7 | Models → FedAvg (Flower) → Experiments → Analysis → Decision |

The existing data-audit phase (KS matrix, NLOS ratios, normalisation) is unchanged — it simply now
runs on the **processed tables this pipeline produces** instead of on assumed-existing files.

---

### Sources
- [GNSS NLOS Signal Classification Based on ML and Pseudorange Residual Check (Sun et al., Frontiers/PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9117752/) — 5-feature set + reference-satellite residual labeling (10 m threshold)
- [Robust ML-based GNSS NLOS detector with multi-frequency features (Frontiers 2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10416230/) · [ML GNSS signal classification & weighting (Satellite Navigation)](https://satellite-navigation.springeropen.com/articles/10.1186/s43020-023-00101-w)
- [Kaggle — GNSS LOS/NLOS CLASSIFICATION competition](https://www.kaggle.com/competitions/gnss-classification)
- [gnss_lib_py (Stanford NAV Lab, GitHub)](https://github.com/Stanford-NavLab/gnss_lib_py) · [RINEX obs tutorial](https://gnss-lib-py.readthedocs.io/en/latest/tutorials/parsers/tutorials_rinex_obs_notebook.html) · [SV models / elevation-azimuth](https://gnss-lib-py.readthedocs.io/en/latest/tutorials/utils/tutorials_sv_models_notebook.html)
- [pyrtklib: RTKLIB in Python (IPNL-POLYU, GitHub)](https://github.com/IPNL-POLYU/pyrtklib) · [pyrtklib paper (arXiv)](https://arxiv.org/html/2409.12996v1) · [rtklib-py (rtklibexplorer)](https://rtklibexplorer.wordpress.com/2022/04/20/a-python-version-of-rtklib/)
- [UrbanNav dataset (IPNL-POLYU, GitHub)](https://github.com/IPNL-POLYU/UrbanNavDataset) · [UrbanNav paper (NAVIGATION 2023)](https://navi.ion.org/content/70/4/navi.602) · [GNSS NLOS Pseudorange Correction based on Skymask (PolyU)](https://www.polyu.edu.hk/aae/ipn-lab/us/publications/Conference/GNSS%20NLOS%20Pseudorange%20Correction%20based%20on%20Skymask%20for%20Smartphone%20Applications.pdf)
