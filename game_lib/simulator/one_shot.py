"""Games that are over after one simultaneous choice."""

from collections.abc import Callable

import torch

from game_lib.core.base_simulator import BaseTreeSimulator
from game_lib.core.space import ActionSpace
from game_lib.core.state import State


class OneShotGame(BaseTreeSimulator):
    """A game in one line: everybody chooses, then everybody is paid.

    Rock, paper, scissors::

        OneShotGame(2, Discrete(3), lambda a: win[a[:, 0, 0], a[:, 1, 0]])

    Args:
        num_players: Number of seats.
        action_space: What a player chooses.
        payoff: ``actions [N, P, dims] -> payoffs [N, P]``.
    """

    def __init__(
        self,
        num_players: int,
        action_space: ActionSpace,
        payoff: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        self.num_players, self.action_space = num_players, action_space
        self.observation_size = num_players
        self.payoff = payoff

    def root(self, games: int, device: torch.device | str) -> State:
        """Nobody has chosen."""
        return State(over=torch.zeros(games, dtype=torch.bool, device=device))

    def apply(self, state: State, action: torch.Tensor) -> tuple[State, torch.Tensor]:
        """Pays."""
        return state.replace(over=torch.ones_like(state.over)), self.payoff(action)

    def observe(self, state: State) -> torch.Tensor:
        """A seat sees only which seat it is."""
        seat = torch.eye(self.num_players, device=state.device)
        return seat.expand(len(state), -1, -1)

    def done(self, state: State) -> torch.Tensor:
        """Over after the choice."""
        return state.over
