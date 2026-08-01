"""Data-engineering pipeline (Phase BD): raw RINEX -> position -> per-satellite features.

Two stages, each with its own on-disk artifact (run separately):
- ``solve``    Stage 1 — RINEX -> ``.pos.csv`` + ``.sat.csv`` (RTKLIB via pyrtklib)
- ``features`` Stage 2 — ``.sat.csv`` -> ``.features.csv`` (feature engineering)
"""
