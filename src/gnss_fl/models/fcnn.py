"""FCNN baseline (Phase B3): 9 -> 128 -> 128 -> 64 -> 2 with ReLU + dropout.

Treats features independently — no mechanism to model inter-feature relationships.
"""

from __future__ import annotations

import torch
from torch import nn


class FCNN(nn.Module):
    def __init__(
        self,
        in_features: int = 9,
        hidden_dims: tuple[int, ...] = (128, 128, 64),
        dropout: float = 0.30,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        # Layer construction implemented in Phase B3.
        self.in_features = in_features
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 9) -> (B, 2)
        raise NotImplementedError("Phase B3")
