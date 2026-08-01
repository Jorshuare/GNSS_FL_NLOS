# GNSS-FL — Federated NLOS Detection: FCNN vs FT-Transformer

Does a Transformer architecture (FT-Transformer) outperform a standard neural network (FCNN) for
GNSS **NLOS detection** under **federated learning** across heterogeneous cities (Hong Kong, Tokyo,
Xu et al.)? This repository is the prototype that answers that question end to end.

> **Status:** scaffolding. Architecture is finalized; experiment phases not yet implemented.


## Install

```bash
# Local development (M1 Mac — analysis & code only, no training)
pip install -e ".[dev]"

# On Kaggle (training) — from the public GitHub repo, plus the analysis extras
pip install "gnss_fl[analysis] @ git+https://github.com/Jorshuare/GNSS_FL_NLOS.git"
```

## Layout

| Path | Purpose |
|---|---|
| `src/gnss_fl/` | The installable package: `data`, `models`, `federated`, `eval`, `viz`, `reporting`, `utils` |
| `configs/` | Hydra config groups — the single source of truth for every knob |
| `scripts/` | Thin CLI entry points (no logic) |
| `notebooks/` | Exploration + the Kaggle runner; never pipeline logic |
| `results/` | Committed canonical CSVs the paper cites |
| `reports/` | Per-phase reports |
| `paper/` | LaTeX; figures/tables generated from `results/` |
| `tests/` | Invariant + logic tests (run in CI, CPU-only) |

## Data sources

Raw GNSS data is **not** committed (see `.gitignore`); download it from the original sources and
place it under `data/`. Processed feature tables are produced by the pipeline (see
[docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)).

| Client | Dataset | Source |
|---|---|---|
| Hong Kong | UrbanNav-HK-Medium-Urban-1 (RINEX + SPAN-CPT ground truth + skymask) | [IPNL-POLYU/UrbanNavDataset](https://github.com/IPNL-POLYU/UrbanNavDataset) |
| Tokyo | UrbanNav-Tokyo (Odaiba, Shinjuku) | [IPNL-POLYU/UrbanNavDataset](https://github.com/IPNL-POLYU/UrbanNavDataset) |
| Xu et al. | Kaggle GNSS LOS/NLOS classification | [kaggle.com/competitions/gnss-classification](https://www.kaggle.com/competitions/gnss-classification) |

> **UrbanNav citation:** Hsu, Kubo, Wen, Chen, Liu, Suzuki, Meguro, *"UrbanNav: An Open-Sourced
> Multisensory Dataset for Benchmarking Positioning Algorithms Designed for Urban Areas,"* ION GNSS+ 2021.
> Processing uses [RTKLIB](http://www.rtklib.com/) (via `pyrtklib`), matching how the data was generated.

## Reproduce

```bash
# Run the 4 configurations × 3 seeds (Hydra multirun)
python scripts/train.py --multirun experiment=fcnn_fedavg,ftt_fedavg seed=42,7,123

# Aggregate runs → canonical results, then regenerate every figure and table
python scripts/analyze.py
python scripts/make_paper_assets.py
```

## License

MIT — see [LICENSE](LICENSE).
