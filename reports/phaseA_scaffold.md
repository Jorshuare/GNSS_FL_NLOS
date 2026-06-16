# Report — Phase A: Research, Architecture & Scaffold

- **Status:** ✅ done
- **Code / notebooks:** repo skeleton (this commit); design in [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md)
- **Date:** 2026-06-15

## 1. Objective
Before writing experiment code, decide the architecture, repository structure, and workflows from
current best practice across the FL / ML / RSE communities, then stand up a tested, CI-guarded
package skeleton (no experiment logic).

## 2. What was done
- **Deep research** across FL frameworks (Flower, FedML, NVFlare/OpenFL, FederatedScope, LEAF),
  ML project templates (Cookiecutter DS, lightning-hydra-template, Hydra/OmegaConf), tracking &
  reproducibility (W&B/MLflow/DVC, seeds, NeurIPS checklist), non-IID FL evaluation/statistics, and
  publication-figure styling. Synthesized into [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).
- **Decisions locked** (ARCHITECTURE.md §9): field-standard Flower design via a minimal
  Flower-compatible engine ([ADR-0001](../docs/decisions/0001-fl-engine.md)); file-first tracking;
  Kaggle installs from public GitHub; MIT license.
- **Scaffold built:** `src/` package (`gnss_fl`) with the full module layout (design-bearing stubs
  that raise `NotImplementedError` with the phase they belong to); Hydra `configs/` (dataset, model,
  strategy, experiment ×4, viz); thin `scripts/` entry points; `tests/`; `pyproject.toml`; pre-commit;
  GitHub Actions CI; `.gitignore`; `data/manifest.yaml`; README; `git init`.

## 3. Verified facts / results
- `pip install -e ".[dev]"` succeeds on Python 3.13 (local) — `requires-python` capped `<3.14`
  (Hydra 1.3 argparse breaks on 3.14); CI pinned to 3.11 to match Kaggle.
- `ruff check` clean; `black --check` clean (37 files).
- `pytest`: **10 passed** — package import/version, the 9-feature + label-polarity contract, the
  SHA-256 helper, and Hydra composition of the base config + all four experiment configs + the
  E=1 / grad-clip=1.0 strategy invariants.
- CLI verified: `python scripts/train.py experiment=ftt_fedavg seed=7 --cfg job --resolve` composes a
  fully resolved config (FT-Transformer + FedAvg + seed override flow correctly); all four
  experiments compose.

## 4. Caveats discovered
- **Python 3.14 incompatibility** with Hydra 1.3 (`@hydra.main` argparse `LazyCompletionHelp`).
  Mitigated by capping `requires-python <3.14`; develop on 3.11–3.13, Kaggle is 3.11.
- **`@hydra.main` must live in the standalone `scripts/train.py`**, not in the installed package
  (`gnss_fl.run`), or config-path resolution fails ("Primary config module 'configs' not found").
  `run(cfg)` stays a pure library function; the removed `gnss-fl-train` console-script entry would
  have re-introduced this — documented entry point is `python scripts/train.py`.
- No real datasets present yet; `data/manifest.yaml` hashes are `TBD` (filled in Phase B0/B1).
- Repo is initialized with `git init` but has **no GitHub remote yet** — required before the Kaggle
  install path works.

## 5. Sign-off → next phase
Scaffold green and reproducible. Ready for **Phase B0 (Environment & Setup)**: create the GitHub
remote, set up Kaggle API + dataset upload, and confirm `pip install` from GitHub works inside a
Kaggle notebook. First experiment code lands in Phase B1 (data audit), which will also activate the
data-invariant tests.
