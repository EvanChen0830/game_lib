"""The interface of a value of histories."""

from abc import ABC, abstractmethod

import torch

from game_lib.core.base_method import Batch, Metrics
from game_lib.core.base_simulator import BaseSimulator


class BaseValue(ABC):
    """What a seat can expect if somebody takes an option now and all play their policies after.

    It is only used in training, so it may see hidden information: a history is
    described by ``simulator.privileged(state)``. Seats have separate values.
    """

    @staticmethod
    def sizes(simulator: BaseSimulator) -> tuple[int, int]:
        """Numbers that describe a history, and numbers in an answer."""
        history = simulator.privileged(simulator.reset(1, 0)).shape[1]
        return history, simulator.num_players * simulator.action_space.size

    @abstractmethod
    def options(self, history: torch.Tensor, seat: int, outputs: int) -> torch.Tensor:
        """Values of every option of every player.

        Args:
            history: Shape ``[N, F]``.
            seat: Whose payoff is valued.
            outputs: ``P * size``.

        Returns:
            Shape ``[N, P * size]``; zeros as long as nothing was learned.
        """

    @abstractmethod
    def learn(self, batch: Batch, seat: int, seed: int) -> Metrics:
        """Learns from the games of one round.

        Args:
            batch: ``inputs [M, F]``: histories; ``target [M, P * size]``: what was seen to
                follow; ``counts``: which targets were seen, same shape; ``weight [M]``.
            seat: Whose payoff it is.
            seed: Seed of this round.

        Returns:
            Numbers for the log.
        """

    @abstractmethod
    def state_dict(self) -> dict:
        """What was learned."""

    @abstractmethod
    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
