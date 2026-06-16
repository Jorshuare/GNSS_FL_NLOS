"""Centralised cross-city baseline (Phase B4): train on one city, test on another.

No federation. Trains a model on the train_client for ``crosscity_epochs`` and evaluates
on the test_client with no adaptation. The accuracy drop quantifies the cross-city
generalisation problem that FL aims to address. Run for both architectures.
"""

from __future__ import annotations


def run_crosscity(model_cfg, train_data, test_data, epochs: int, logger) -> dict:
    """Train on ``train_data``, evaluate on ``test_data`` → metrics incl. cross-city drop."""
    raise NotImplementedError("Phase B4")
