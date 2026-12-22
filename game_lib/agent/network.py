"""Agents given by a network."""

from collections.abc import Callable

import torch

from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_model import BaseModel
from game_lib.core.state import State


class NetworkAgent(BaseAgent):
    """A network, and a function that turns its outputs into a policy.

    Args:
        model: The network. Observations are moved to its device and policies back.
        head: ``(outputs [M, size], legal [M, size]) -> policy [M, size]``: softmax, regret
            matching, always the best, ...
    """

    def __init__(
        self,
        model: BaseModel,
        head: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        self.model, self.head = model, head

    @torch.no_grad()
    def policy(
        self, observation: torch.Tensor, legal: torch.Tensor, memory: State
    ) -> tuple[torch.Tensor, State]:
        """Runs the network."""
        device = self.model.centre.device
        outputs = self.model(observation.to(device, torch.float32))
        return self.head(outputs, legal.to(device)).to(observation.device), memory
