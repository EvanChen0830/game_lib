"""Kuhn poker."""

import itertools

import torch

from game_lib.core.base_simulator import BaseTreeSimulator
from game_lib.core.space import Discrete
from game_lib.core.state import State

PASS, BET = 0, 1
_DEALS = list(itertools.permutations(range(3), 2))


class KuhnPoker(BaseTreeSimulator):
    """Three cards, two players, one bet; worth -1/18 to the first player.

    The smallest poker with bluffing, and a game whose solution is known: the
    first test of any learner of imperfect-information games.
    """

    num_players = 2
    action_space = Discrete(2)
    observation_size = 2 + 3 + 3 * 2  # seat, card, history (3 moves x pass or bet)

    def root(self, games: int, device: torch.device | str) -> State:
        """Cards are not dealt yet (-1)."""
        none = torch.full((games, 3), -1, device=device)
        return State(card=none[:, :2], history=none)

    def chance(self, state: State) -> torch.Tensor:
        """The six deals, before the first move."""
        return (state.card[:, :1] < 0).float().expand(-1, len(_DEALS)) / len(_DEALS)

    def apply_chance(self, state: State, outcome: torch.Tensor) -> State:
        """Deals a card to each player."""
        return state.replace(card=torch.tensor(_DEALS, device=state.device)[outcome])

    def _moves(self, state: State) -> torch.Tensor:
        return (state.history >= 0).sum(-1)

    def active(self, state: State) -> torch.Tensor:
        """The players take turns."""
        return torch.nn.functional.one_hot(self._moves(state) % 2, 2).bool()

    def apply(self, state: State, action: torch.Tensor) -> tuple[State, torch.Tensor]:
        """Adds a move and pays when the hand is over."""
        moves, game = self._moves(state), torch.arange(len(state), device=state.device)
        history = state.history.clone()
        history[game, moves] = action[game, moves % 2, 0]
        after = state.replace(history=history)
        first, second, third = history.unbind(-1)
        higher = torch.where(state.card[:, 0] > state.card[:, 1], 1.0, -1.0)
        bets = 1 + ((second == BET) & (first == BET) | (third == BET)).float()
        gain = torch.where((first == BET) & (second == PASS), 1.0, higher * bets)
        gain = torch.where((second == BET) & (third == PASS), -1.0, gain)
        gain = torch.where(self.done(after), gain, 0.0)
        return after, torch.stack([gain, -gain], -1)

    def done(self, state: State) -> torch.Tensor:
        """Over after two moves, unless the second one answers a pass with a bet."""
        first, second, third = state.history.unbind(-1)
        return (third >= 0) | ((second >= 0) & ~((first == PASS) & (second == BET)))

    def observe(self, state: State) -> torch.Tensor:
        """Seat, own card and all moves so far."""
        one_hot = torch.nn.functional.one_hot
        moves = one_hot(state.history + 1, 3)[..., 1:].flatten(1)  # [N, 6]
        card = one_hot(state.card + 1, 4)[..., 1:]  # [N, 2, 3]
        seat = torch.eye(2, device=state.device).expand(len(state), -1, -1)
        return torch.cat([seat, card, moves[:, None].expand(-1, 2, -1)], -1).float()
