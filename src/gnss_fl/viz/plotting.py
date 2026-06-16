"""Plotting helpers — the ONLY place matplotlib is configured (Phase B6).

Every figure goes through :func:`apply_style` and the shared palette so all paper assets
are visually consistent. No figure code elsewhere touches rcParams directly.
"""

from __future__ import annotations

from omegaconf import DictConfig


def apply_style(viz_cfg: DictConfig) -> None:
    """Load the packaged mplstyle and register the colourblind-safe palette."""
    raise NotImplementedError("Phase B6")
