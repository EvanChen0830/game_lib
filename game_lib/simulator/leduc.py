"""Leduc hold'em."""

import torch

from game_lib.core.base_simulator import BaseTreeSimulator
from game_lib.core.space import Discrete
from game_lib.core.state import State

FOLD, CALL, RAISE = 0, 1, 2
_SLOTS = 4  # most moves in one betting round: check, raise, raise, call


class LeducPoker(BaseTreeSimulator):
    """Six cards (three ranks, two suits), two betting rounds, one public card.

    Both players put in 1. Raises add 2 in the first round and 4 in the second,
    at most two raises per round. A public card is dealt between the rounds; a
    pair with it wins, otherwise the higher rank. Worth about -0.0856 to the
    first player (Southey et al. 2005 describe the game).
    """

    num_players = 2
    action_space = Discrete(3)
    observation_size = 2 + 3 + 3 + 2 * _SLOTS * 3  # seat, own rank, public rank, moves

    def root(self, games: int, device: torch.device | str) -> State:
        """No card is dealt; both have paid the ante."""
        return State(
            card=torch.full((games, 3), -1, device=device),  # player 0, player 1, public
            history=torch.full((games, 2, _SLOTS), -1, device=device),
            paid=torch.ones((games, 2), device=device),
            stage=torch.zeros(games, dtype=torch.long, device=device),  # 0, 1, or 2 when over
        )

    def _next_card(self, state: State) -> torch.Tensor:
        """Which card nature deals now: 0, 1, 2, or 3 for none."""
        dealt = (state.card >= 0).sum(-1)
        public = (dealt == 2) & (state.stage == 1)
        return torch.where((dealt < 2) | public, dealt, 3)

    def chance(self, state: State) -> torch.Tensor:
        """Every card that is still in the deck alike."""
        deck = torch.ones(len(state), 7, device=state.device)
        deck.scatter_(1, torch.where(state.card >= 0, state.card, 6), 0.0)
        deck = deck[:, :6] * (self._next_card(state) < 3)[:, None]
        return deck / deck.sum(-1, keepdim=True).clamp(min=1)

    def apply_chance(self, state: State, outcome: torch.Tensor) -> State:
        """Deals one card."""
        place = self._next_card(state)[:, None]
        return state.replace(card=state.card.scatter(1, place, outcome[:, None]))

    def _round(self, state: State) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Current round's moves ``[N, 4]``, how many there are, and who moves."""
        game = torch.arange(len(state), device=state.device)
        moves = state.history[game, state.stage.clamp(max=1)]
        count = (moves >= 0).sum(-1)
        return moves, count, count % 2

    def active(self, state: State) -> torch.Tensor:
        """The players take turns; the first player opens both rounds."""
        return torch.nn.functional.one_hot(self._round(state)[2], 2).bool()

    def legal(self, state: State) -> torch.Tensor:
        """Folding needs a raise to answer; a round has at most two raises."""
        moves, _, player = self._round(state)
        behind = state.paid.gather(1, player[:, None]) < state.paid.gather(1, 1 - player[:, None])
        may_raise = (moves == RAISE).sum(-1, keepdim=True) < 2
        options = torch.cat([behind, torch.ones_like(behind), may_raise], -1)
        return options[:, None].expand(-1, 2, -1)

    def apply(self, state: State, action: torch.Tensor) -> tuple[State, torch.Tensor]:
        """Adds a move; pays when somebody folds or the second round ends."""
        game = torch.arange(len(state), device=state.device)
        _, count, player = self._round(state)
        move = action[game, player, 0]
        history = state.history.clone()
        history[game, state.stage, count] = move
        other = state.paid[game, 1 - player]
        extra = torch.where(state.stage == 0, 2.0, 4.0) * (move == RAISE)
        paid = state.paid.clone()
        paid[game, player] = torch.where(move == FOLD, paid[game, player], other + extra)
        closed = (move == CALL) & (count > 0)
        stage = torch.where(move == FOLD, 2, state.stage + closed.long())
        after = state.replace(history=history, paid=paid, stage=stage)

        rank = state.card.div(2, rounding_mode="floor")
        strength = rank[:, :2] + 10 * (rank[:, :2] == rank[:, 2:])
        shown = (strength[:, 0] - strength[:, 1]).sign().float()
        folded = torch.where(player == 0, -1.0, 1.0)
        winner = torch.where(move == FOLD, folded, shown)
        gain = winner * paid.min(-1).values * (stage == 2)
        return after, torch.stack([gain, -gain], -1)

    def done(self, state: State) -> torch.Tensor:
        """Over after a fold or two rounds."""
        return state.stage == 2

    def observe(self, state: State) -> torch.Tensor:
        """Seat, own rank, public rank and all moves so far."""
        one_hot = torch.nn.functional.one_hot
        rank = torch.where(state.card >= 0, state.card.div(2, rounding_mode="floor"), -1)
        rank = one_hot(rank + 1, 4)[..., 1:]  # [N, 3, 3]
        moves = one_hot(state.history + 1, 4)[..., 1:].flatten(1)
        seat = torch.eye(2, device=state.device).expand(len(state), -1, -1)
        shared = torch.cat([rank[:, 2], moves], -1)[:, None].expand(-1, 2, -1)
        return torch.cat([seat, rank[:, :2], shared], -1).float()
