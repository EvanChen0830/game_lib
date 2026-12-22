"""The interface of a learning rule."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch

from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent

Batch = dict[str, torch.Tensor]
Metrics = dict[str, float]


class BaseMethod(ABC):
    """How the player of one or several seats learns.

    One round of learning is ``collect`` (play and measure) and then ``update``
    (learn from it). Regret minimisation and reinforcement learning differ only
    inside these two, so they can learn in the same game at the same time.

    Attributes:
        learns: Whether a trainer should give this method turns.
    """

    learns = True

    @abstractmethod
    def collect(
        self, arena: Arena, agents: Sequence[BaseAgent], seats: Sequence[int], seed: int
    ) -> tuple[Batch, Metrics]:
        """Plays and measures.

        Args:
            arena: The game, with every seat's utility.
            agents: The agent of every seat; this method's own seats hold ``acting()``.
            seats: This method's seats.
            seed: Seed of this round.

        Returns:
            Data to learn from, and numbers for the log.
        """

    @abstractmethod
    def update(self, batch: Batch, seed: int) -> Metrics:
        """Learns from one batch and returns numbers for the log."""

    @abstractmethod
    def acting(self) -> BaseAgent:
        """The newest policy: what others learn against."""

    def result(self) -> BaseAgent:
        """The policy to use after training. Default: the newest; for CFR it is the average."""
        return self.acting()

    def rounds(self) -> BaseAgent:
        """The policies of all rounds as a mixture that all seats draw from together.

        That joint play is what learning without regret converges to (a coarse correlated
        equilibrium), with any number of players and any payoffs.
        """
        raise NotImplementedError(f"{type(self).__name__} does not keep the policies of its rounds")

    @abstractmethod
    def state_dict(self) -> dict:
        """Everything needed to go on as if training had not stopped."""

    @abstractmethod
    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""


class Frozen(BaseMethod):
    """A player that does not learn, e.g. a rule or a trained opponent.

    Args:
        agent: What it plays.
    """

    learns = False

    def __init__(self, agent: BaseAgent) -> None:
        self.agent = agent

    def collect(
        self, arena: Arena, agents: Sequence[BaseAgent], seats: Sequence[int], seed: int
    ) -> tuple[Batch, Metrics]:
        """Collects nothing."""
        return {}, {}

    def update(self, batch: Batch, seed: int) -> Metrics:
        """Learns nothing."""
        return {}

    def acting(self) -> BaseAgent:
        """The fixed agent."""
        return self.agent

    def rounds(self) -> BaseAgent:
        """The fixed agent, which was the same in every round."""
        return self.agent

    def state_dict(self) -> dict:
        """Nothing changes, so nothing is stored."""
        return {}

    def load_state_dict(self, state: dict) -> None:
        """Nothing to restore."""
