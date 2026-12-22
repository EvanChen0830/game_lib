"""The interface of a network."""

from abc import ABC, abstractmethod

import torch
from torch import nn


class BaseModel(nn.Module, ABC):
    """A function from observations to numbers, with its scales learned from data.

    Subclasses implement ``body`` on normalised inputs. ``prepare`` measures the
    scales once, before training, so that a learning rule never has to know the
    units of a game.

    Args:
        inputs: Numbers per observation.
        outputs: Numbers per answer.
    """

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.inputs, self.outputs = inputs, outputs
        self.register_buffer("centre", torch.zeros(inputs))
        self.register_buffer("spread", torch.ones(inputs))
        self.register_buffer("scale", torch.ones(()))

    @abstractmethod
    def body(self, inputs: torch.Tensor) -> torch.Tensor:
        """Maps normalised inputs ``[M, inputs]`` to answers in units of ``scale``."""

    def prepare(self, observation: torch.Tensor, target: torch.Tensor | None = None) -> None:
        """Measures the scale of the inputs and, if given, of the targets.

        Args:
            observation: Typical inputs, shape ``[M, inputs]``.
            target: Typical targets of any shape.
        """
        observation = observation.float()
        self.centre.copy_(observation.mean(0))
        spread = observation.std(0, correction=0)
        self.spread.copy_(torch.where(spread > 1e-6, spread, 1.0))
        if target is not None:
            self.scale.copy_(target.float().square().mean().sqrt().clamp(min=1e-6))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Answers for observations ``[M, inputs]``, shape ``[M, outputs]``."""
        inputs = ((observation - self.centre) / self.spread).clamp(-6, 6)
        return self.body(inputs) * self.scale
