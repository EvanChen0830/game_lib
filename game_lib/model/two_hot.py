"""Regression by classification."""

from collections.abc import Callable

import torch

from game_lib.core.base_model import BaseModel


def squash(value: torch.Tensor) -> torch.Tensor:
    """Compresses large numbers like a square root (Pohlen et al. 2018)."""
    return value.sign() * ((value.abs() + 1).sqrt() - 1) + 1e-3 * value


def unsquash(value: torch.Tensor) -> torch.Tensor:
    """Inverse of ``squash``."""
    root = (1 + 4e-3 * (value.abs() + 1 + 1e-3)).sqrt()
    return value.sign() * (((root - 1) / 2e-3).square() - 1)


class TwoHotModel(BaseModel):
    """Learns the distribution of a target over bins and answers with its mean.

    For targets with rare huge values. Under a squared error such a value pulls
    the whole fit; here it only moves some probability to an outer bin. The bins
    are evenly spaced on a compressed scale, and a target is split between the
    two bins next to it (Schrittwieser et al. 2020).

    Args:
        inputs: Numbers per observation.
        outputs: Numbers per answer.
        inner_fn: ``(inputs, outputs) -> network``; it is asked for ``outputs * bins`` numbers.
        bins: Number of bins.
        limit: The outer bins, in units of the 90% quantile of the targets' sizes. Targets
            beyond them count as if they were there.
    """

    def __init__(
        self,
        inputs: int,
        outputs: int,
        inner_fn: Callable[[int, int], BaseModel],
        bins: int = 51,
        limit: float = 50.0,
    ) -> None:
        super().__init__(inputs, outputs)
        self.inner = inner_fn(inputs, outputs * bins)
        self.bins = bins
        end = float(squash(torch.tensor(limit, dtype=torch.float64)))
        self.register_buffer("grid", torch.linspace(-end, end, bins))
        self.register_buffer("middle", unsquash(torch.linspace(-end, end, bins).double()).float())

    def size_of(self, typical: torch.Tensor) -> torch.Tensor:
        """A quantile, which rare huge values do not change."""
        some = typical.abs().flatten()[:1_000_000]  # torch.quantile takes no more than 16 million
        spread = typical.square().mean().sqrt()
        return torch.maximum(some.quantile(0.9), 0.05 * spread)  # not 0 if most targets are 0

    def _logits(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.inner(inputs).unflatten(-1, (self.outputs, self.bins))

    def body(self, inputs: torch.Tensor) -> torch.Tensor:
        """Mean of the distributions."""
        return self._logits(inputs).softmax(-1) @ self.middle

    def loss(self, observation: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Cross-entropy against the two bins next to the target."""
        point = squash(target / self.scale).clamp(self.grid[0], self.grid[-1])
        place = (point - self.grid[0]) / (self.grid[1] - self.grid[0])
        low = place.floor().clamp(max=self.bins - 2).long()
        upper = place - low
        chances = self._logits(self.normalised(observation)).log_softmax(-1)
        pick = lambda which: chances.gather(-1, which[..., None])[..., 0]
        return -((1 - upper) * pick(low) + upper * pick(low + 1))
