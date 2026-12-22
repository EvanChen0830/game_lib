"""A batch of games as plain data."""

from collections.abc import Callable, Sequence

import torch


class State:
    """Named tensors that share their first dimension, one row per game.

    A state is a value: indexing copies it. ``state[rows]`` selects games,
    ``state.repeat(k)`` makes branches, and nothing done to the copies changes
    the original. A field may itself be a ``State``.

    Args:
        **fields: Tensors (or states) with ``N`` rows each.
    """

    def __init__(self, **fields: "torch.Tensor | State") -> None:
        self.fields = fields

    def __getattr__(self, name: str) -> "torch.Tensor | State":
        fields = self.__dict__.get("fields", {})
        if name not in fields:
            raise AttributeError(f"no field '{name}'; this state has {', '.join(fields)}")
        return fields[name]

    def __len__(self) -> int:
        return len(next(iter(self.fields.values())))

    def __getitem__(self, rows: torch.Tensor) -> "State":
        return self.map(lambda field: field[rows])

    def map(self, change: Callable[..., "torch.Tensor | State"], *others: "State") -> "State":
        """Applies a function to every field.

        Args:
            change: Receives the field of this state and the same field of the others.
            *others: States with the same fields.

        Returns:
            The state made of the results.
        """
        return State(**{
            name: change(field, *(other.fields[name] for other in others))
            for name, field in self.fields.items()
        })

    def replace(self, **fields: "torch.Tensor | State") -> "State":
        """Returns a state with some fields changed or added."""
        return State(**{**self.fields, **fields})

    def repeat(self, count: int) -> "State":
        """Returns every game ``count`` times in a row."""
        return self[torch.arange(len(self), device=self.device).repeat_interleave(count)]

    def put(self, rows: torch.Tensor, new: "State") -> "State":
        """Returns a state whose given rows are taken from another one.

        Args:
            rows: Rows to change, shape ``[M]``.
            new: Their new content, ``M`` rows.
        """
        def change(old: "torch.Tensor | State", part: "torch.Tensor | State") -> object:
            if isinstance(old, State):
                return old.put(rows, part)
            return old.index_copy(0, rows, part)

        return self.map(change, new)

    def clone(self) -> "State":
        """Returns a copy that shares no memory with this state."""
        return self.map(lambda field: field.clone())

    def keep_(self, order: torch.Tensor) -> "State":
        """Like ``state[order]``, but reuses this state's memory.

        Args:
            order: Which game goes to every place, shape ``[K]``, ``K <= N``. A game may stay
                where it is or come from a place that is cut off (``order[i] == i`` or
                ``order[i] >= K``), so that only the moved games are copied.

        Returns:
            The first ``K`` places. This state itself must not be used any more.
        """
        moved = (order != torch.arange(len(order), device=order.device)).nonzero()[:, 0]
        if (order[moved] < len(order)).any():
            raise ValueError("keep_ can only fetch games from the places that are cut off")

        def change(field: "torch.Tensor | State") -> "torch.Tensor | State":
            if isinstance(field, State):
                return field.keep_(order)
            field[moved] = field[order[moved]]
            return field[: len(order)]

        return self.map(change)

    def to(self, device: torch.device | str) -> "State":
        """Moves every field to a device."""
        return self.map(lambda field: field.to(device))

    @property
    def device(self) -> torch.device:
        """Device of the first field."""
        return next(iter(self.fields.values())).device

    @staticmethod
    def cat(states: Sequence["State"]) -> "State":
        """Joins batches of games with the same fields."""
        def join(*parts: "torch.Tensor | State") -> "torch.Tensor | State":
            return State.cat(parts) if isinstance(parts[0], State) else torch.cat(parts)

        return states[0].map(join, *states[1:])
