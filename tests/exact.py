"""Helpers for comparing samples with exact numbers."""

import torch

from game_lib.agent import fingerprint
from game_lib.core import BaseTreeSimulator, Discrete, State


def random_strategy(tree, seed):
    generator = torch.Generator().manual_seed(seed)
    outputs = torch.randn(tree.legal.shape, generator=generator).double()
    return tree.space.distribution(outputs, tree.legal)


def summed(tree, batch, games):
    """Weighted regrets per information set, divided by the games, and the error of that."""
    place = torch.searchsorted(tree.keys, fingerprint(batch["observation"]))
    regret = batch["regret"].double() * batch["weight"][:, None]
    total = torch.zeros_like(tree.uniform()).index_add_(0, place, regret)
    square = torch.zeros_like(total).index_add_(0, place, regret**2)
    return total / games, square.sqrt() / games


class Twice(BaseTreeSimulator):
    """Three players choose at the same time, see it, and choose again; random payoffs."""

    num_players = 3
    action_space = Discrete(2)
    observation_size = 3 + 3

    def __init__(self):
        generator = torch.Generator().manual_seed(0)
        self.first = torch.randn(8, 3, generator=generator)
        self.second = torch.randn(8, 8, 3, generator=generator)

    def root(self, games, device):
        return State(moves=torch.full((games, 2, 3), -1), step=torch.zeros(games).long())

    def apply(self, state, action):
        moves = state.moves.clone()
        moves[torch.arange(len(state)), state.step] = action[..., 0]
        code = (moves.clamp(min=0) * torch.tensor([4, 2, 1])).sum(-1)
        first, second = self.first[code[:, 0]], self.second[code[:, 0], code[:, 1]]
        reward = torch.where(state.step[:, None] == 0, first, second)
        return state.replace(moves=moves, step=state.step + 1), reward

    def observe(self, state):
        seat = torch.eye(3).expand(len(state), -1, -1)
        return torch.cat([seat, state.moves[:, :1].expand(-1, 3, -1).float()], -1)

    def done(self, state):
        return state.step == 2
