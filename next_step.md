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
| B1 | Data Audit & Characterisation | pending |
| B2 | Federated Client Structure | pending |
| B3 | Model Architecture Definitions | pending |
| B4 | FedAVG Training Loop | pending |
| B5 | Experiment Execution | pending |
| B6 | Analysis & Visualisation | pending |
| B7 | Interpretation & Decision | pending |

## What Phase B0 must deliver

- **GitHub remote** created and the scaffold pushed (public — required for the Kaggle install path).
- Kaggle CLI + `kaggle.json` credentials on the Mac; API connection verified.
- The three processed datasets uploaded as a **Kaggle dataset** (stable path); `data/manifest.yaml`
  hashes/row-counts filled in.
- Kaggle notebook configured (GPU T4 x2, persistence Files Only, internet on).
- **Verify:** in a Kaggle cell, `pip install "gnss_fl[analysis] @ git+https://github.com/<user>/gnss-fl.git"`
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

## Working agreement
One phase at a time. End each phase with a `reports/phaseNN_*.md` and an update to this file.
Local dev on Python 3.11–3.13 (not 3.14). Run `pytest` + `ruff` + `black` before every commit.
