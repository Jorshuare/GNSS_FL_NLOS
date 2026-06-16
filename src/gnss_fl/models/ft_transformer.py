"""FT-Transformer (Phase B3).

Stages: (1) per-feature tokenisation into ``embed_dim`` embeddings -> nine tokens;
(2) prepend a learnable CLS token, then ``num_layers`` Transformer encoder layers with
``num_heads``-head self-attention (explicitly models inter-feature dependencies);
(3) classification head on the final CLS representation -> two logits.
"""

from __future__ import annotations

import torch
from torch import nn


class FTTransformer(nn.Module):
    def __init__(
        self,
        in_features: int = 9,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.10,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 9) -> (B, 2)
        raise NotImplementedError("Phase B3")
