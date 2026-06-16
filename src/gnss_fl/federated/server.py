"""Federation driver — builds Flower apps and runs the simulation (ADR-0002, Phase B4).

In Phase B4 this assembles a ``ServerApp`` (our :class:`~gnss_fl.federated.strategy.FedAvg`
subclass) and a ``ClientApp`` (from ``client.build_client_fn``) and executes them with
``flwr.simulation.run_simulation`` for ``num_rounds`` over the three city clients.

Flower handles the broadcast -> local fit -> aggregate cycle and guarantees each client
starts each round from the current global parameters (the "fresh global copy each round"
invariant we would otherwise have to enforce by hand). After each round the global model is
evaluated on the global test set + per-client test sets; metrics go to ``metrics.csv``.

Import-safe stub for now (no ``flwr`` import until the dependency is added in Phase B0/B4).
"""

from __future__ import annotations


def run_federation(strategy, clients, global_test_set, num_rounds: int, logger) -> dict:
    """Build the Flower ServerApp/ClientApp and call ``run_simulation``; return history."""
    raise NotImplementedError("Phase B4: wire flwr ServerApp/ClientApp + run_simulation")
