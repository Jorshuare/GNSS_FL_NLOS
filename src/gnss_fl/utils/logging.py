"""File-first metric logging (decided in ARCHITECTURE.md §1.3).

The canonical source of truth is a per-run ``metrics.csv`` (one row per round/seed). No
hosted tracker is required; an optional dashboard layer may mirror these rows later.
"""

from __future__ import annotations


class CsvLogger:
    """Append-only per-round metrics writer; flushes each row so Kaggle crashes lose nothing."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = output_dir

    def log_round(self, row: dict) -> None:
        raise NotImplementedError("Phase B4")
