"""CFR on sampled games, one table row per information set."""

from collections.abc import Callable, Sequence

import torch

from game_lib.agent.tabular import TabularAgent, fingerprint
from game_lib.cfr.average import own_play
from game_lib.cfr.estimator.base import BaseEstimator
from game_lib.cfr.formulas import Accumulate
from game_lib.cfr.matching import regret_matching
from game_lib.cfr.table import KeyedTable
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import BaseMethod, Batch, Metrics
from game_lib.core.random import derive
from game_lib.core.space import Discrete


class MonteCarloCFR(BaseMethod):
    """MCCFR (Lanctot et al. 2009): like ``TabularCFR``, but regrets are measured by playing.

    The game is never written out: rows are added when a situation first comes
    up, so only the situations that occur have to fit in memory. How games are
    sampled is the estimator's business: ``ExternalSampling()``,
    ``OutcomeSampling(.6)``, or ``OutcomeSampling(.6, TabularValue())``, which is
    VR-MCCFR.

    Args:
        space: The game's action space.
        estimator: How regrets are measured.
        games: Games per round and seat.
        accumulate: As for ``TabularCFR``; so are ``weight`` and ``preview``.
        weight: See there.
        preview: See there.
    """

    def __init__(
        self,
        space: Discrete,
        estimator: BaseEstimator,
        games: int = 1024,
        accumulate: Accumulate = lambda total, new, t: total + new,
        weight: Callable[[int], float] = lambda t: 1.0,
        preview: Accumulate = lambda total, new, t: total,
    ) -> None:
        self.space, self.estimator, self.games = space, estimator, games
        self.accumulate, self.weight, self.preview = accumulate, weight, preview
        self.round = 0
        columns = ("legal", "regret", "latest", "total")
        self.table = KeyedTable(**dict.fromkeys(columns, space.size))

    def collect(
        self, arena: Arena, agents: Sequence[BaseAgent], seats: Sequence[int], seed: int
    ) -> tuple[Batch, Metrics]:
        """Measures regrets in each of the seats, and plays the games for the average."""
        parts, notes = [], []
        for seat in seats:
            part, metrics = self.estimator.estimate(
                arena, agents, seat, self.games, derive(seed, seat)
            )
            parts.append(part)
            notes.append(metrics)
        batch = {name: torch.cat([part[name] for part in parts]) for name in parts[0]}
        played = own_play(arena, agents, seats, self.games, derive(seed, -1))
        batch |= {f"own_{name}": column for name, column in played.items()}
        return batch, {k: sum(note[k] for note in notes) / len(notes) for k in notes[0]}

    def _rows(self, observation: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Finds or adds the rows of some decisions."""
        rows = self.table.reserve(fingerprint(observation).cpu())
        self.table["legal"][rows] = legal.double().cpu()
        return rows

    def update(self, batch: Batch, seed: int) -> Metrics:
        """Adds the round to the totals."""
        self.round += 1
        table = self.table
        rows = self._rows(batch["observation"], batch["legal"])
        played = self._rows(batch["own_observation"], batch["own_legal"])
        rows = table.find(fingerprint(batch["observation"]).cpu())  # new rows moved the old ones
        table["latest"] = table.summed(rows, batch["regret"] * batch["weight"][:, None])
        table["latest"] /= self.games
        table["regret"] = self.accumulate(table["regret"], table["latest"], self.round)
        table["total"] = table["total"] + self.weight(self.round) * table.summed(
            played, batch["own_policy"]
        )
        return {"information_sets": len(table)}

    def _agent(self, numbers: torch.Tensor) -> TabularAgent:
        policy = regret_matching(self.space, numbers, self.table["legal"] > 0)
        # Situations that never came up have no regrets yet.
        return TabularAgent(self.table.keys, policy.float(), otherwise=self.space.uniform)

    def acting(self) -> TabularAgent:
        """Regret matching on the totals."""
        table = self.table
        return self._agent(self.preview(table["regret"], table["latest"], self.round))

    def result(self) -> TabularAgent:
        """The average strategy, which is what converges."""
        return self._agent(self.table["total"])

    def state_dict(self) -> dict:
        """The table, the round, and what the estimator learned."""
        return {
            "round": self.round,
            "table": self.table.state_dict(),
            "estimator": self.estimator.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.round = state["round"]
        self.table.load_state_dict(state["table"])
        self.estimator.load_state_dict(state["estimator"])
