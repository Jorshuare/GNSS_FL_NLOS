"""Model factory — instantiate either architecture from a Hydra config.

New models plug in here (open/closed): add a class and register it; the training loop
never changes. Uses Hydra's ``_target_`` instantiation, so configs stay declarative.
"""

from __future__ import annotations

from omegaconf import DictConfig
from torch import nn


def build_model(cfg: DictConfig) -> nn.Module:
    """Instantiate the model described by ``cfg.model`` (via ``hydra.utils.instantiate``)."""
    raise NotImplementedError("Phase B3")
