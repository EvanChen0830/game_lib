"""Keeps the newest."""

import torch

from game_lib.core.base_storage import BaseStorage


class RingStorage(BaseStorage):
    """The newest ``capacity`` rows."""

    def places(self, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Overwrites the oldest rows."""
        return torch.arange(count), (self.seen + torch.arange(count)) % self.capacity
