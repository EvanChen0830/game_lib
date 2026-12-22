"""The interface of something that can sit in a seat."""

from abc import ABC, abstractmethod

import torch

from game_lib.core.random import Draw
from game_lib.core.state import State


class BaseAgent(ABC):
    """A policy: from what a seat sees to how it chooses.

    Rules, networks, tables and mixtures of them are all agents, so any of them
    can play against any other.

    Attributes:
        together: Whether ``begin`` gets the same random numbers in every seat. Mixtures that
            draw together play the same round of training together.
    """

    together: bool = False

    @abstractmethod
    def policy(
        self, observation: torch.Tensor, legal: torch.Tensor, memory: State
    ) -> tuple[torch.Tensor, State]:
        """Chooses for ``M`` seats, possibly of different games.

        Args:
            observation: What the seats see, shape ``[M, observation_size]``.
            legal: Allowed options, shape ``[M, size]``.
            memory: What this agent remembers of each game, ``M`` rows.

        Returns:
            Policies, shape ``[M, size]``, and the memory to keep.
        """

    def begin(self, draw: Draw) -> State:
        """Makes the private memory for new games.

        An agent without memory keeps the default. A recurrent network starts
        its hidden state here; a mixture draws which member plays.

        Args:
            draw: Random numbers, one row per game.

        Returns:
            Memory with one row per game.
        """
        return State(nothing=draw.key[:, None][:, :0])

    def components(self) -> list[tuple[float, "BaseAgent"]]:
        """The memoryless agents among which this one draws at the start of a game."""
        return [(1.0, self)]
