"""A network for observations that contain a list of past events."""

import torch
from torch import nn

from game_lib.core.base_model import BaseModel
from game_lib.model.mlp import MLP


class EventPoolModel(BaseModel):
    """Reads a history of past events, newest first, beside ordinary inputs.

    Every event goes through the same small layer; a few learned weightings over
    recency add them up; the sums join the other inputs in an MLP.

    Args:
        inputs: Numbers per observation.
        outputs: Numbers per answer.
        start: Column where the history begins.
        events: Events in the history.
        features: Numbers per event, stored event by event.
        channels: Units of the layer that reads an event.
        pools: Number of weightings over recency.
        width: Units per hidden layer of the MLP.
        depth: Hidden layers of the MLP.
    """

    def __init__(
        self,
        inputs: int,
        outputs: int,
        start: int,
        events: int,
        features: int,
        channels: int = 12,
        pools: int = 4,
        width: int = 64,
        depth: int = 2,
    ) -> None:
        super().__init__(inputs, outputs)
        self.start, self.events, self.features = start, events, features
        self.end = start + events * features
        self.read = nn.Linear(features, channels)
        memory = 4.0 ** torch.arange(pools)  # from the newest event to a long average
        weights = torch.exp(-torch.arange(events)[:, None] / memory)  # [events, pools]
        self.weights = nn.Parameter(weights / weights.sum(0))
        self.rest = MLP(inputs - events * features + channels * pools, outputs, width, depth)

    def prepare(self, observation: torch.Tensor, *targets: object, **more: object) -> None:
        """Measures scales; a feature has the same scale for every event in the history."""
        super().prepare(observation, *targets, **more)
        past = observation[:, self.start : self.end].float().reshape(-1, self.features)
        spread = past.std(0, correction=0)
        self.centre[self.start : self.end] = 0
        self.spread[self.start : self.end] = torch.where(spread > 1e-6, spread, 1.0).repeat(
            self.events
        )

    def body(self, inputs: torch.Tensor) -> torch.Tensor:
        """Reads the history, pools it, and joins the other inputs."""
        past = inputs[:, self.start : self.end].unflatten(1, (self.events, self.features))
        read = torch.relu(self.read(past))  # [M, events, channels]
        pooled = torch.einsum("mec,ep->mpc", read, self.weights).flatten(1)
        return self.rest.body(
            torch.cat([inputs[:, : self.start], inputs[:, self.end :], pooled], 1)
        )
