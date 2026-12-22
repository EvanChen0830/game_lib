"""Keeps everything."""

import torch

from game_lib.core.base_storage import BaseStorage


class AppendStorage(BaseStorage):
    """Every sample ever seen, as Deep CFR wants it when it fits in memory.

    Args:
        device: Where the rows live.
        dtypes: Stored type per column.
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        dtypes: dict[str, torch.dtype] | None = None,
    ) -> None:
        super().__init__(2**62, device, dtypes)

    def places(self, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Puts new rows behind the old ones."""
        return torch.arange(count), self.size + torch.arange(count)
