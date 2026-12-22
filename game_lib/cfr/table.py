"""A table that grows with the situations that come up."""

import torch

from game_lib.agent.tabular import lookup


class KeyedTable:
    """Rows of numbers that are found by a 64-bit key.

    Args:
        **sizes: Width of every named column.
    """

    def __init__(self, **sizes: int) -> None:
        self.keys = torch.zeros(0, dtype=torch.long)
        self.columns = {
            name: torch.zeros(0, size, dtype=torch.float64) for name, size in sizes.items()
        }

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.columns[name]

    def __setitem__(self, name: str, values: torch.Tensor) -> None:
        self.columns[name] = values

    def find(self, keys: torch.Tensor) -> torch.Tensor:
        """Rows of the keys, -1 where a key is new; shape ``[M]``."""
        return lookup(self.keys, keys)

    def reserve(self, keys: torch.Tensor) -> torch.Tensor:
        """Rows of the keys, shape ``[M]``; new keys get a row of zeros."""
        merged = torch.cat([self.keys, keys]).unique()
        if len(merged) > len(self.keys):
            place = lookup(merged, self.keys)
            for name, old in self.columns.items():
                self.columns[name] = old.new_zeros(len(merged), old.shape[1])
                self.columns[name][place] = old
            self.keys = merged
        return self.find(keys)

    def summed(self, rows: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Adds up values that belong to the same row, shape ``[I, width]``."""
        total = torch.zeros(len(self), values.shape[1], dtype=torch.float64)
        return total.index_add_(0, rows, values.double().cpu())

    def state_dict(self) -> dict:
        """Keys and columns."""
        return {"keys": self.keys, "columns": dict(self.columns)}

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.keys, self.columns = state["keys"], dict(state["columns"])
