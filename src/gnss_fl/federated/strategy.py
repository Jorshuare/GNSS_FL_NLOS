"""Aggregation strategy — a thin subclass of Flower's FedAvg (ADR-0002).

We do NOT hand-write aggregation. In Phase B4 ``FedAvg`` below becomes a subclass of
``flwr.server.strategy.FedAvg`` that overrides ``aggregate_fit`` / ``aggregate_evaluate``
only to record per-round metrics to our file-first ``metrics.csv``. Aggregation itself is
Flower's standard sample-count weighted mean. Other strategies (FedProx, FedAdam, ...) are
config swaps to other built-in Flower strategies for the full-paper ablations.

This stub is import-safe (no ``flwr`` import yet) so the scaffold's CI stays green before
the dependency is added and verified in Phase B0/B4.
"""

from __future__ import annotations


class FedAvg:
    """Placeholder for the Flower FedAvg subclass (wired up in Phase B4).

    Carries the strategy hyper-parameters from ``configs/strategy/fedavg.yaml`` so the
    Hydra ``_target_`` instantiation contract is stable now and the implementation can be
    filled in without touching configs or tests.
    """

    def __init__(self, num_rounds: int = 50, local_epochs: int = 1, **kwargs: object) -> None:
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.kwargs = kwargs
