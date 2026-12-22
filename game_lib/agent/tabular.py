"""Agents given by a table."""

from collections.abc import Callable

import torch

from game_lib.core.base_agent import BaseAgent
from game_lib.core.random import mix
from game_lib.core.state import State


def fingerprint(observation: torch.Tensor) -> torch.Tensor:
    """Gives every distinct observation a 64-bit number.

    Args:
        observation: Shape ``[M, D]``.

    Returns:
        Shape ``[M]``, dtype int64. Equal observations get equal numbers.
    """
    bits = (observation.float() + 0.0).view(torch.int32).long()  # + 0.0 turns -0.0 into 0.0
    column = mix(torch.arange(observation.shape[1], device=observation.device))
    return mix(bits + column).sum(-1)


def lookup(keys: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    """Finds numbers in a sorted list.

    Args:
        keys: Sorted, without repetitions, shape ``[I]``.
        wanted: Shape ``[M]``.

    Returns:
        Positions in ``keys``, or -1 where a number is missing, shape ``[M]``.
    """
    padded = torch.cat([keys, keys.new_zeros(1)])  # so that every position can be read
    place = torch.searchsorted(keys, wanted)
    found = (place < len(keys)) & (padded[place] == wanted)
    return torch.where(found, place, -1)


class TabularAgent(BaseAgent):
    """One policy per information set.

    Args:
        keys: Fingerprints of the information sets, sorted, shape ``[I]``.
        table: Policies, shape ``[I, size]``.
        otherwise: ``legal -> policy`` for observations that are not in the table. ``None``: such
            an observation is an error.
    """

    def __init__(
        self,
        keys: torch.Tensor,
        table: torch.Tensor,
        otherwise: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.keys, self.table, self.otherwise = keys, table, otherwise

    def policy(
        self, observation: torch.Tensor, legal: torch.Tensor, memory: State
    ) -> tuple[torch.Tensor, State]:
        """Looks the observations up.

        Raises:
            KeyError: If an observation is not in the table and there is no ``otherwise``.
        """
        place = lookup(self.keys, fingerprint(observation).to(self.keys.device))
        known = place >= 0
        if known.all():
            return self.table[place].to(observation.device), memory
        if self.otherwise is None:
            raise KeyError("an observation is not in the table: it belongs to another game")
        policy = self.otherwise(legal).to(self.table)
        policy[known] = self.table[place[known]]
        return policy.to(observation.device), memory
