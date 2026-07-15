"""Shallow MLP for cross-modal identity consistency classification."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class FusionMLP(nn.Module):
    """
    Lightweight binary classifier over concatenated multimodal features.

    Designed to train in seconds on CPU for the local toy pipeline.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (256, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")

        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, hidden),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev = hidden
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch,)."""
        return self.net(x).squeeze(-1)
