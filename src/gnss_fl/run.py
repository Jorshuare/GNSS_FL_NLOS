"""Single library entry point shared by the CLI and the Kaggle runner notebook.

``run(cfg)`` is the one function both the Mac CLI (``scripts/train.py``) and the Kaggle
notebook call, so there is exactly one execution path to test and reproduce. The Hydra
``@hydra.main`` decorator lives in ``scripts/train.py`` (a standalone script with reliable
file-relative config resolution); the Kaggle notebook composes the config via
``initialize_config_dir`` and calls ``run`` directly.
"""

from __future__ import annotations

from omegaconf import DictConfig


def run(cfg: DictConfig) -> dict:
    """Execute one experiment run (one seed). Dispatches on ``cfg.protocol``.

    fedavg    -> data -> clients -> federation -> metrics.csv
    crosscity -> data -> centralised train/test baseline -> metrics.csv
    """
    raise NotImplementedError("Phases B4-B5 wire data/models/federated/eval together here")
