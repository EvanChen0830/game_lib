"""Hunters and a runner on a grid."""

import torch

from game_lib.core.base_simulator import BaseSimulator
from game_lib.core.random import Draw
from game_lib.core.space import Discrete
from game_lib.core.state import State

_MOVES = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))


class Pursuit(BaseSimulator):
    """Several hunters try to step onto one runner; everybody moves at once.

    The grid wraps around. The last seat is the runner. When a hunter stands on
    the runner, every hunter gets 1, the runner loses 1, and the game ends;
    otherwise it ends after ``length`` steps with nothing for anybody.

    Args:
        hunters: Number of hunters.
        size: Width and height of the grid.
        length: Most steps in a game.
    """

    action_space = Discrete(len(_MOVES))

    def __init__(self, hunters: int = 2, size: int = 7, length: int = 20) -> None:
        self.num_players, self.size, self.length = hunters + 1, size, length
        self.observation_size = self.num_players + 4 * hunters + 1

    def initial(self, draw: Draw) -> State:
        """Puts the hunters anywhere but on the runner."""
        cells = self.size * self.size
        runner = (draw(1) * cells).long()
        gap = 1 + (draw(self.num_players - 1) * (cells - 1)).long()
        cell = torch.cat([(runner + gap) % cells, runner], -1)
        place = torch.stack([cell.div(self.size, rounding_mode="floor"), cell % self.size], -1)
        time = torch.zeros(len(place), dtype=torch.long, device=cell.device)
        return State(place=place, time=time)

    def _caught(self, place: torch.Tensor) -> torch.Tensor:
        return (place[:, :-1] == place[:, -1:]).all(-1).any(-1)

    def transition(
        self, state: State, action: torch.Tensor, draw: Draw
    ) -> tuple[State, torch.Tensor]:
        """Moves everybody."""
        move = torch.tensor(_MOVES, device=state.device)[action[..., 0]]  # [N, P, 2]
        after = State(place=(state.place + move) % self.size, time=state.time + 1)
        reward = self._caught(after.place).float()[:, None].repeat(1, self.num_players)
        reward[:, -1] *= -1
        return after, reward

    def done(self, state: State) -> torch.Tensor:
        """Over when the runner is caught or time is up."""
        return self._caught(state.place) | (state.time >= self.length)

    def observe(self, state: State) -> torch.Tensor:
        """Seat, the way to everybody else (as angles, since the grid wraps), and the time."""
        players = self.num_players
        way = state.place[:, None] - state.place[:, :, None]  # [N, seat, other, 2]
        other = ~torch.eye(players, dtype=torch.bool, device=state.device)
        way = way[:, other].unflatten(1, (players, players - 1)) * (2 * torch.pi / self.size)
        seat = torch.eye(players, device=state.device).expand(len(state), -1, -1)
        time = (state.time / self.length)[:, None, None].expand(-1, players, 1)
        return torch.cat([seat, way.sin().flatten(2), way.cos().flatten(2), time], -1)
