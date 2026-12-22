"""Measuring regrets by playing."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch

from game_lib.core.arena import Arena, Decision, Table
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import Batch, Metrics
from game_lib.core.random import EXPLORE, stream
from game_lib.core.space import Discrete


class BaseEstimator(ABC):
    """Turns games into samples ``observation, legal, regret, weight`` of one seat.

    The sum of ``weight * regret`` over the rows of an information set, divided
    by the number of games, estimates its counterfactual regret, up to a factor
    that is the same in every round. A table adds these sums up; a network is
    fitted to the regrets, each row counting by its weight.
    """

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

    def state_dict(self) -> dict:
        """What the estimator has learned. Default: nothing."""
        return {}

    def load_state_dict(self, state: dict) -> None:  # noqa: B027 (learning nothing is normal)
        """Inverse of ``state_dict``."""


def explored(
    space: Discrete, table: Table, decision: Decision, seat: int, share: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lets a seat draw evenly instead of by its policy now and then.

    Args:
        space: The game's action space.
        table: The games.
        decision: What was decided in them.
        seat: Who explores.
        share: How often every head is drawn evenly.

    Returns:
        The chances the seat draws with, shape ``[N, size]``, and its actions, ``[N, dims]``.
    """
    even = space.uniform(decision.legal[:, seat])
    chances = share * even + (1 - share) * decision.policy[:, seat]
    numbers = stream(table.state.seed, table.state.clock, EXPLORE)(space.dims)
    return chances, space.sample(chances, numbers)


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
