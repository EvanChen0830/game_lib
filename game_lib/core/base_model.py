"""The interface of a network."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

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
        self.register_buffer("scale", torch.ones(outputs))

    @abstractmethod
    def body(self, inputs: torch.Tensor) -> torch.Tensor:
        """Maps normalised inputs ``[M, inputs]`` to answers in units of ``scale``."""

    def prepare(
        self,
        observation: torch.Tensor,
        target: torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
        groups: Sequence[int] | None = None,
    ) -> None:
        """Measures the scale of the inputs and, if given, of the targets.

        Args:
            observation: Typical inputs, shape ``[M, inputs]``.
            target: Typical targets, shape ``[M, outputs]``.
            counts: Which targets mean something, same shape. ``None``: all.
            groups: Group of every output; outputs of a group share one scale, so that their
                sizes stay comparable. ``None``: one group.
        """
        observation = observation.float()
        self.centre.copy_(observation.mean(0))
        spread = observation.std(0, correction=0)
        self.spread.copy_(torch.where(spread > 1e-6, spread, 1.0))
        if target is None:
            return
        target = target.float()
        counts = torch.ones_like(target, dtype=torch.bool) if counts is None else counts
        groups = torch.tensor(groups or [0] * self.outputs, device=target.device)
        scale = torch.ones(self.outputs, device=target.device)
        for group in groups.unique():
            mine = groups == group
            scale[mine] = self.size_of(target[:, mine][counts[:, mine]]).clamp(min=1e-6)
        self.scale.copy_(scale)

    def size_of(self, typical: torch.Tensor) -> torch.Tensor:
        """The unit in which targets are learned. Default: their root mean square."""
        return typical.square().mean().sqrt()

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Answers for observations ``[M, inputs]``, shape ``[M, outputs]``."""
        return self.body(self.normalised(observation)) * self.scale

    def normalised(self, observation: torch.Tensor) -> torch.Tensor:
        """Inputs in units of their spread."""
        return ((observation - self.centre) / self.spread).clamp(-6, 6)

    def loss(self, observation: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """How wrong each answer is, shape ``[M, outputs]``. Default: squared error.

        Args:
            observation: Shape ``[M, inputs]``.
            target: Shape ``[M, outputs]``, in its own units.
        """
        return ((self(observation) - target) / self.scale).square()
