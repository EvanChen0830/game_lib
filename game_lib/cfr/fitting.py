"""Fitting networks to samples."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from game_lib.core.base_method import Batch
from game_lib.core.base_model import BaseModel
from game_lib.core.base_storage import BaseStorage


@dataclass
class Fitting:
    """How a network is fitted.

    Attributes:
        steps: Optimiser steps.
        batch_size: Samples per step.
        optimizer_fn: ``parameters -> optimizer``.
        device: Where the network is.
    """

    steps: int = 500
    batch_size: int = 1024
    optimizer_fn: Callable[..., torch.optim.Optimizer] = lambda p: torch.optim.Adam(p, 2e-3)
    device: torch.device | str = "cpu"

    def __call__(
        self,
        model: BaseModel,
        storage: BaseStorage,
        loss: Callable[[BaseModel, Batch], torch.Tensor],
        generator: torch.Generator,
    ) -> float:
        """Takes the steps.

        Args:
            model: Changed in place.
            storage: Where samples are drawn from.
            loss: ``(model, rows) -> number``.
            generator: Source of randomness (CPU).

        Returns:
            Mean loss of the last tenth of the steps.
        """
        optimizer, losses = self.optimizer_fn(model.parameters()), []
        for _ in range(self.steps):
            rows = storage.sample(self.batch_size, generator)
            value = loss(model, {name: column.to(self.device) for name, column in rows.items()})
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
            losses.append(value.detach())
        return float(torch.stack(losses[-max(1, self.steps // 10) :]).mean())


def create(model_fn: Callable[[], BaseModel], seed: int, device: torch.device | str) -> BaseModel:
    """Makes a network whose first weights depend only on ``seed``."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return model_fn().to(device)


def regression(model: BaseModel, rows: Batch) -> torch.Tensor:
    """Mean loss over the targets that count, weighted by sample.

    Args:
        model: The network.
        rows: ``inputs [M, D]``, ``target [M, outputs]``, ``counts`` (same shape, bool) and
            ``weight [M]``.
    """
    loss = model.loss(rows["inputs"].float(), rows["target"]) * rows["weight"][:, None]
    return (loss * rows["counts"]).sum() / rows["counts"].sum()


@torch.no_grad()
def explained(model: BaseModel, rows: Batch) -> float:
    """Share of the variance of the targets that the network explains (R squared).

    Labels are noisy, so on samples the network has not seen this cannot get above the share
    of the labels that is signal (``signal_share`` of ``Rollout``).

    Args:
        model: The network.
        rows: As for ``regression``.
    """
    answer = model(rows["inputs"].float())
    counts = rows["counts"] * rows["weight"][:, None]
    mean = (counts * rows["target"]).sum(0) / counts.sum(0).clamp(min=1e-12)
    error = (counts * (answer - rows["target"]).square()).sum()
    return float(1 - error / (counts * (rows["target"] - mean).square()).sum().clamp(min=1e-12))
