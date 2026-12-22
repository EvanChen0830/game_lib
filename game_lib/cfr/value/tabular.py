"""One value per history."""

import torch

from game_lib.agent.tabular import fingerprint
from game_lib.cfr.table import KeyedTable
from game_lib.cfr.value.base import BaseValue
from game_lib.core.base_method import Batch, Metrics


class TabularValue(BaseValue):
    """A running average per history and option (Schmid et al. 2019).

    Args:
        rate: How far a value moves towards the mean of a round's targets.
    """

    def __init__(self, rate: float = 0.5) -> None:
        self.rate = rate
        self.tables: dict[int, KeyedTable] = {}

    def options(self, history: torch.Tensor, seat: int, outputs: int) -> torch.Tensor:
        """See ``BaseValue``."""
        values = torch.zeros(len(history), outputs, dtype=torch.float64)
        if seat in self.tables:
            place = self.tables[seat].find(fingerprint(history).cpu())
            known = place >= 0
            values[known] = self.tables[seat]["value"][place[known]]
        return values.float().to(history.device)

    def learn(self, batch: Batch, seat: int, seed: int) -> Metrics:
        """See ``BaseValue``."""
        table = self.tables.setdefault(seat, KeyedTable(value=batch["target"].shape[1]))
        rows = table.reserve(fingerprint(batch["inputs"]).cpu())
        weight = batch["counts"] * batch["weight"][:, None]
        count = table.summed(rows, weight)
        mean = table.summed(rows, weight * batch["target"]) / count.clamp(min=1e-300)
        table["value"] = torch.where(
            count > 0, table["value"] + self.rate * (mean - table["value"]), table["value"]
        )
        return {"histories": len(table)}

    def state_dict(self) -> dict:
        """The tables."""
        return {seat: table.state_dict() for seat, table in self.tables.items()}

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.tables = {seat: KeyedTable() for seat in state}
        for seat, table in self.tables.items():
            table.load_state_dict(state[seat])
