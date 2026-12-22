"""Agents given by a formula."""

from collections.abc import Callable

import torch

from game_lib.core.base_agent import BaseAgent
from game_lib.core.space import ActionSpace
from game_lib.core.state import State


class RuleAgent(BaseAgent):
    """A policy written as a function.

    Args:
        rule: ``(observation [M, D], legal [M, size]) -> policy [M, size]``, for example
            ``lambda observation, legal: space.greedy(observation[:, :3], legal)``.
    """

    def __init__(self, rule: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        self.rule = rule

    def policy(
        self, observation: torch.Tensor, legal: torch.Tensor, memory: State
    ) -> tuple[torch.Tensor, State]:
        """Applies the rule."""
        return self.rule(observation, legal), memory


class UniformAgent(RuleAgent):
    """Prefers nothing.

    Args:
        space: The game's action space.
    """

    def __init__(self, space: ActionSpace) -> None:
        super().__init__(lambda observation, legal: space.uniform(legal))
