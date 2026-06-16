"""Run provenance for reproducibility (Phase B0+).

Writes ``run_meta.json`` next to each run's metrics: git SHA, seed, resolved config,
library versions, and dataset hashes from ``data/manifest.yaml``. This is what makes a
result traceable back to exact code + data + config.
"""

from __future__ import annotations

from omegaconf import DictConfig


def write_run_meta(cfg: DictConfig, output_dir: str) -> None:
    """Capture git SHA, seed, versions, and dataset hashes to ``run_meta.json``."""
    raise NotImplementedError("Phase B0")
