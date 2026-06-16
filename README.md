# GNSS-FL — Federated NLOS Detection: FCNN vs FT-Transformer

Does a Transformer architecture (FT-Transformer) outperform a standard neural network (FCNN) for
GNSS **NLOS detection** under **federated learning** across heterogeneous cities (Hong Kong, Tokyo,
Xu et al.)? This repository is the prototype that answers that question end to end.

> **Status:** scaffolding. Architecture is finalized; experiment phases not yet implemented.
> See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and [CLAUDE.md](CLAUDE.md) for the
> phased method. The live work pointer is [next_step.md](next_step.md).

## Install

```bash
# Local development (M1 Mac — analysis & code only, no training)
pip install -e ".[dev]"

# On Kaggle (training) — from the public GitHub repo, plus the analysis extras
pip install "gnss_fl[analysis] @ git+https://github.com/<user>/gnss-fl.git"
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
