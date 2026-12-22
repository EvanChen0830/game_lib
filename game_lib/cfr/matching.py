"""From regrets to policies."""

import torch

from game_lib.core.space import Discrete


def regret_matching(
    space: Discrete, regret: torch.Tensor, legal: torch.Tensor, greedy: bool = False
) -> torch.Tensor:
    """Plays every option in proportion to its positive regret, head by head.

    Args:
        space: The game's action space.
        regret: Shape ``[M, size]``.
        legal: Shape ``[M, size]``.
        greedy: Where no regret is positive, take the largest one (as Deep CFR does) instead of
            every legal option alike (as tabular CFR does).

    Returns:
        Policies, shape ``[M, size]``.
    """
    positive = regret.clamp(min=0) * legal
    total = space.per_head(positive)
    otherwise = space.greedy(regret, legal) if greedy else space.uniform(legal).to(regret.dtype)
    return torch.where(total > 0, positive / total.clamp(min=1e-30), otherwise)
