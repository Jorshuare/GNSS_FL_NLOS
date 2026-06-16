"""Generate every paper figure from canonical results CSVs (Phase B6).

Each function reads ``results/*.csv`` and writes to ``paper/figures/``. Figures are a pure
function of committed results — no manual steps — so the paper is reproducible from code.
"""

from __future__ import annotations


def accuracy_vs_round(results_dir: str, out_dir: str) -> None:
    """Core figure: global accuracy vs round, FCNN vs FTT, mean +/- std band."""
    raise NotImplementedError("Phase B6")


def per_client_bars(results_dir: str, out_dir: str) -> None:
    """Grouped final-round per-client accuracy bars (FCNN vs FTT)."""
    raise NotImplementedError("Phase B6")
