"""Generate paper tables (LaTeX + Markdown) from canonical results CSVs (Phase B6).

Covers the results summary table and the cross-city drop table. Output to ``paper/tables/``.
"""

from __future__ import annotations


def results_summary_table(results_dir: str, out_dir: str) -> None:
    """Global acc/F1 (mean +/- std), per-client acc, cross-city drop — FCNN vs FTT."""
    raise NotImplementedError("Phase B6")
