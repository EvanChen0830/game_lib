"""Keeps an even sample of everything."""

import torch

from game_lib.core.base_storage import BaseStorage


class ReservoirStorage(BaseStorage):
    """At most ``capacity`` rows, each row ever offered being kept with the same chance."""

    def places(self, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Reservoir sampling (Vitter 1985, algorithm R) for a whole batch."""
        number = self.seen + torch.arange(count)
        chance = torch.rand(count, dtype=torch.float64, generator=generator)
        place = torch.where(number < self.capacity, number, (chance * (number + 1)).long())
        kept = (place < self.capacity).nonzero()[:, 0]
        return kept, place[kept]
