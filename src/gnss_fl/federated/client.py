"""Federated client — a Flower ``NumPyClient``, one per city (ADR-0002, Phase B4).

In Phase B4 this becomes a ``flwr.client.NumPyClient`` whose ``get_parameters`` /
``set_parameters`` / ``fit`` / ``evaluate`` wrap local PyTorch training over one
:class:`gnss_fl.data.partition.ClientData`. The client only sees its own data and returns
weights, never raw data; gradients are clipped at ``grad_clip_norm`` during local training.

Import-safe stub for now (no ``flwr`` import until the dependency is added in Phase B0/B4).
"""

from __future__ import annotations


def build_client_fn(clients, model_cfg, strategy_cfg):
    """Return a Flower ``client_fn`` mapping a client id -> a configured ``NumPyClient``.

    ``run_simulation`` calls this to materialise each city's client on demand. Phase B4.
    """
    raise NotImplementedError("Phase B4: implement flwr NumPyClient + client_fn")
