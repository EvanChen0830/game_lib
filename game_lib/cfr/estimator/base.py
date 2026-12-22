"""Measuring regrets by playing."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch

from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import Batch, Metrics
from game_lib.core.space import Discrete


class BaseEstimator(ABC):
    """Turns games into samples ``observation, legal, regret`` of one seat."""

    @abstractmethod
    def estimate(
        self, arena: Arena, agents: Sequence[BaseAgent], seat: int, games: int, seed: int
    ) -> tuple[Batch, Metrics]:
        """Plays and measures.

        Args:
            arena: The game, with every seat's utility.
            agents: The agent of every seat.
            seat: Whose regrets are wanted.
            games: Games to start.
            seed: Seed of the batch.

        Returns:
            One row per decision, and numbers for the log.
        """


def regrets(
    space: Discrete, values: torch.Tensor, policy: torch.Tensor, legal: torch.Tensor
) -> torch.Tensor:
    """Regret of every option against the policy of its own head.

    Args:
        space: The game's action space.
        values: What each option was worth, the other heads as drawn, shape ``[M, size]``.
        policy: Shape ``[M, size]``.
        legal: Shape ``[M, size]``.
    """
    return (values - space.per_head(values * policy)) * legal
