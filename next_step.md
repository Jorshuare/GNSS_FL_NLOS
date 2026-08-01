# Next Step — Phase B0: Environment & Setup
> Current pointer: Phase A (research + architecture + scaffold) is complete and verified — package
> installs, lint clean, 10/10 tests pass, all configs compose. Next is **Phase B0**: GitHub remote,
> Kaggle API, dataset upload, and confirming the GitHub install works inside a Kaggle notebook.

## Decisions locked
- **FL engine:** adopt **Flower (`flwr`) + simulation runtime from the start** ([ADR-0002](docs/decisions/0002-adopt-flower.md), supersedes ADR-0001). Develop on Python **3.11–3.12** (flwr is preview-only on 3.13).
- **Tracking:** file-first only. **Kaggle install:** from public GitHub. **License:** MIT.
- **Git:** commits authored under the user only — **no Claude/Co-Authored-By trailer**. `CLAUDE.md` and `*.docx` are gitignored (kept local, not pushed).

## Where we are

| Phase | Name | Status |
|---|---|---|
| A | Research, Architecture & Scaffold | ✅ done ([report](reports/phaseA_scaffold.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)) |
| B0 | Environment & Setup | ⏭️ next |
| **BD** | **Data Engineering — raw → features → labels** ([docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)) | 🚧 Stage 1 (.pos) + Stage 2 (features) done & verified on HK; Stage 3 (labels) next |
| B1 | Data Audit & Characterisation (now consumes BD output) | pending |
| B2 | Federated Client Structure | pending |
| B3 | Model Architecture Definitions | pending |
| B4 | FedAVG Training Loop (Flower) | pending |
| B5 | Experiment Execution | pending |
| B6 | Analysis & Visualisation | pending |
| B7 | Interpretation & Decision | pending |

> **Major finding (2026-06-16):** the uploaded data (UrbanNav HK + Tokyo, Kaggle "Xu") is **raw
> RINEX/NMEA + ground truth**, not model-ready feature tables — no extracted features, no NLOS labels
> (except Kaggle train). A new **Phase BD (Data Engineering)** is inserted before the data audit. The
> researched pipeline, tooling ([ADR-0003](docs/decisions/0003-feature-extraction-tooling.md)), and
> labeling strategy are in [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md).

## What Phase B0 must deliver

- **GitHub remote** created and the scaffold pushed (public — required for the Kaggle install path).
- Kaggle CLI + `kaggle.json` credentials on the Mac; API connection verified.
- The three processed datasets uploaded as a **Kaggle dataset** (stable path); `data/manifest.yaml`
  hashes/row-counts filled in.
- Kaggle notebook configured (GPU T4 x2, persistence Files Only, internet on).
- **Verify:** in a Kaggle cell, `pip install "gnss_fl[analysis] @ git+https://github.com/Jorshuare/GNSS_FL_NLOS.git"`
  succeeds and `import gnss_fl` works; the uploaded dataset is readable; `seed_everything` /
  `run_meta` get their torch + git wiring (the two `NotImplementedError("Phase B0")` stubs).

## First code to implement in B0 (small, enabling)
- **Adopt Flower:** add `flwr[simulation]` to `pyproject.toml`; **verify it installs** on Python
  3.11/3.12; adjust `requires-python` if Ray/3.13 is troublesome; regenerate `requirements.lock`.
- `utils/seeding.py` → add `torch.manual_seed` + deterministic flags (+ Flower/Ray seeding).
- `utils/run_meta.py` → capture git SHA, seed, versions (incl. `flwr`), dataset hashes.
- `notebooks/kaggle_runner.ipynb` → the thin runner from `notebooks/README.md`.

> The `federated/` modules are already documented as thin Flower adapters (import-safe stubs); the
> real `flwr` wiring lands in Phase B4 per [ADR-0002](docs/decisions/0002-adopt-flower.md) §tasks.

## Phase BD progress (data engineering)
- **Engine:** RTKLIB via `pyrtklib` (prebuilt wheel, Python 3.11) — [ADR-0003](docs/decisions/0003-feature-extraction-tooling.md) revised; `gnss_lib_py` dropped.
- **Stage 1** `scripts/solve_position.py` → `data/interim/<seq>.pos.csv` (position, PDOP) + `<seq>.sat.csv` (per-sat el/az/residual/C/N0). Verified on HK Medium Urban (293 epochs, HK position, PDOP 1.3).
- **Stage 2** `scripts/extract_features.py` → `<seq>.features.csv` (the 9-feature contract). 7,428 rows, all constellations; unit-tested.
- **Known limitation:** RTKLIB residual only for accepted sats (`vs=1`); excluded (often NLOS) sats → residual NaN. **Stage 3 computes a complete residual for every sat vs ground truth**, which also yields the labels.
- **Next — Stage 3 (labels):** reference-residual (uses `UrbanNav_TST_GT_raw.txt`) + skymask cross-check (`UrbanNav-HK-Medium-Urban-TSTE.csv`) → `nlos` label per observation → model-ready `data/processed/hong_kong.parquet`.

## Data actions still open (from [DATA_PIPELINE.md](docs/DATA_PIPELINE.md) §7)
1. **Get the right HK sequences:** UrbanNav **Medium/Deep/Harsh Urban** RINEX + **skymask CSVs**.
   The uploaded `tunnel` set is the wrong regime for NLOS detection (outage, not reflection).
2. **Confirm the Xu/Kaggle set:** feature-level or raw? And its **license** (research reuse +
   redistribution of derived features). The unlabelled test split is unusable; only labelled train.
3. **Confirm ground truth** exists for each chosen sequence (needed for residual-based labeling).
4. Then add `gnss_lib_py` (+ optionally `pyrtklib`), build the pipeline **one client end-to-end first**
   (HK Medium Urban), validate labels vs the skymask, then scale to Tokyo + Xu.

## Working agreement
One phase at a time. End each phase with a `reports/phaseNN_*.md` and an update to this file.
Local dev on Python 3.11–3.13 (not 3.14). Run `pytest` + `ruff` + `black` before every commit.
