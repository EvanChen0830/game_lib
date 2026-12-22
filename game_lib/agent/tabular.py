"""Agents given by a table."""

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


class TabularAgent(BaseAgent):
    """One policy per information set.

    Args:
        keys: Fingerprints of the information sets, sorted, shape ``[I]``.
        table: Policies, shape ``[I, size]``.
    """

    def __init__(self, keys: torch.Tensor, table: torch.Tensor) -> None:
        self.keys, self.table = keys, table

    def policy(
        self, observation: torch.Tensor, legal: torch.Tensor, memory: State
    ) -> tuple[torch.Tensor, State]:
        """Looks the observations up.

        Raises:
            KeyError: If an observation is not in the table.
        """
        wanted = fingerprint(observation).to(self.keys.device)
        place = torch.searchsorted(self.keys, wanted).clamp(max=len(self.keys) - 1)
        if not torch.equal(self.keys[place], wanted):
            raise KeyError("an observation is not in the table: it belongs to another game")
        return self.table[place].to(observation.device), memory
