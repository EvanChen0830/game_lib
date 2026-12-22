"""A plain network."""

from collections.abc import Callable

import torch
from torch import nn

from game_lib.core.base_model import BaseModel


class MLP(BaseModel):
    """Fully connected layers.

    Args:
        inputs: Numbers per observation.
        outputs: Numbers per answer.
        width: Units per hidden layer.
        depth: Number of hidden layers.
        activation: Makes the function between layers.
    """

    def __init__(
        self,
        inputs: int,
        outputs: int,
        width: int = 64,
        depth: int = 2,
        activation: Callable[[], nn.Module] = lambda: nn.ReLU(),
    ) -> None:
        super().__init__(inputs, outputs)
        sizes = [inputs, *[width] * depth]
        layers = [
            layer
            for before, after in zip(sizes, sizes[1:], strict=False)
            for layer in (nn.Linear(before, after), activation())
        ]
        self.layers = nn.Sequential(*layers, nn.Linear(sizes[-1], outputs))

    def body(self, inputs: torch.Tensor) -> torch.Tensor:
        """Runs the layers."""
        return self.layers(inputs)
