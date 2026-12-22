"""The interface of a measurement."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent


class BaseEvaluator(ABC):
    """Measures a group of agents.

    Attributes:
        play: Which policies a trainer hands over: ``"average"`` (``BaseMethod.result``),
            ``"newest"`` (``acting``) or ``"together"`` (``rounds``).
    """

    play: str = "average"

    @abstractmethod
    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Measures.

        Args:
            arena: The game, with every seat's utility.
            agents: The agent of every seat.
            seed: Seed of the test games.

        Returns:
            Named numbers.
        """
