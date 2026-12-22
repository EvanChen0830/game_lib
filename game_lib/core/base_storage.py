"""The interface of a memory of samples."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping

import torch


class BaseStorage(ABC):
    """Rows of named tensors, all with the same first dimension.

    Subclasses decide only which rows are kept (``places``); storing, sampling
    and saving are shared. Columns are created by the first batch.

    Args:
        capacity: Most rows kept.
        device: Where the rows live.
        dtypes: Stored type per column, e.g. ``{"observation": torch.half}`` to save memory.
    """

    def __init__(
        self,
        capacity: int,
        device: torch.device | str = "cpu",
        dtypes: Mapping[str, torch.dtype] | None = None,
    ) -> None:
        self.capacity, self.device, self.dtypes = capacity, device, dict(dtypes or {})
        self.columns: dict[str, torch.Tensor] = {}
        self.size = 0  # rows in use
        self.seen = 0  # rows ever offered

    def __len__(self) -> int:
        return self.size

    @abstractmethod
    def places(self, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Decides where new rows go.

        Args:
            count: Number of new rows.
            generator: Source of randomness (CPU).

        Returns:
            Which new rows are kept, and the place of each, both of shape ``[K]``. A later row
            may take the place of an earlier one.
        """

    def add(self, batch: Mapping[str, torch.Tensor], generator: torch.Generator) -> None:
        """Offers new rows.

        Args:
            batch: Columns with equally many rows.
            generator: Source of randomness (CPU).
        """
        count = len(next(iter(batch.values())))
        kept, places = self.places(count, generator)
        self.seen += count
        if not len(kept):
            return
        # Where two rows want one place, only the last one is written: index_put with repeated
        # places has no defined order on the GPU.
        places, which = places.unique(return_inverse=True)
        order = torch.arange(len(which))
        kept = kept[torch.zeros_like(places).scatter_reduce(0, which, order, "amax")]
        self.size = max(self.size, int(places.max()) + 1)
        for name, values in batch.items():
            self._reserve(name, values)
            column = self.columns[name]
            column[places.to(self.device)] = values[kept.to(values.device)].to(
                self.device, column.dtype
            )

    def _reserve(self, name: str, values: torch.Tensor) -> None:
        """Creates a column, or makes it longer (by at least half) when it is full."""
        old = self.columns.get(name)
        if old is not None and len(old) >= self.size:
            return
        rows = min(self.capacity, max(self.size, 0 if old is None else len(old) * 3 // 2))
        dtype = self.dtypes.get(name, values.dtype)
        new = torch.zeros((rows, *values.shape[1:]), dtype=dtype, device=self.device)
        if old is not None:
            new[: len(old)] = old
        self.columns[name] = new

    def sample(self, count: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """Draws rows with replacement.

        Args:
            count: Rows to draw.
            generator: Source of randomness (CPU).
        """
        return self.take(torch.randint(self.size, (count,), generator=generator))

    def batches(self, count: int, generator: torch.Generator) -> Iterator[dict[str, torch.Tensor]]:
        """Goes once through all rows in random order, ``count`` at a time."""
        for rows in torch.randperm(self.size, generator=generator).split(count):
            yield self.take(rows)

    def take(self, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns the given rows; half-precision columns come back in single precision."""
        rows = rows.to(self.device)
        taken = {name: column[rows] for name, column in self.columns.items()}
        return {k: v.float() if v.dtype == torch.half else v for k, v in taken.items()}

    def clear(self) -> None:
        """Forgets every row."""
        self.columns, self.size, self.seen = {}, 0, 0

    def state_dict(self) -> dict:
        """The stored rows and counters."""
        columns = {name: column[: self.size].cpu() for name, column in self.columns.items()}
        return {"columns": columns, "size": self.size, "seen": self.seen}

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.columns = {k: v.to(self.device) for k, v in state["columns"].items()}
        self.size, self.seen = state["size"], state["seen"]
