"""Agents against other agents."""

import copy
from collections.abc import Mapping, Sequence

from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_evaluator import BaseEvaluator


class ProgressEvaluator(BaseEvaluator):
    """Whether learning still gets anywhere: the newest policies against the last measured ones.

    Each seat in turn plays its newest policy while the others play theirs of
    the last evaluation. The gain is over the seat's own policy of that time, on
    the same luck.

    Args:
        seats: Seats to measure.
        games: Test games.
        max_steps: Longest game.
    """

    play = "newest"

    def __init__(
        self, seats: Sequence[int], games: int = 2000, max_steps: int | None = None
    ) -> None:
        self.seats, self.games, self.max_steps = seats, games, max_steps
        self.last: list[BaseAgent] | None = None

    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Returns ``progress_SEAT`` and ``progress_SEAT_se``; nothing the first time."""
        last, self.last = self.last, copy.deepcopy(list(agents))  # networks go on learning
        if last is None:
            return {}
        before, result = arena.play(last, self.games, seed, self.max_steps), {}
        for seat in self.seats:
            table = list(last)
            table[seat] = agents[seat]
            gain = arena.play(table, self.games, seed, self.max_steps)[:, seat] - before[:, seat]
            result[f"progress_{seat}"] = float(gain.mean())
            result[f"progress_{seat}_se"] = float(gain.std() / self.games**0.5)
        return result


class CrossPlayEvaluator(BaseEvaluator):
    """What agents earn among others they did not train with.

    Args:
        groups: Name of each group, and its agent for every seat: other runs, older
            checkpoints, rules.
        seats: Seats to measure. The measured agent takes one of them, the group the rest.
        games: Test games.
        max_steps: Longest game.
        play: Which policies are measured; see ``BaseEvaluator``.
    """

    def __init__(
        self,
        groups: Mapping[str, Sequence[BaseAgent]],
        seats: Sequence[int],
        games: int = 2000,
        max_steps: int | None = None,
        play: str = "average",
    ) -> None:
        self.groups, self.seats, self.play = groups, seats, play
        self.games, self.max_steps = games, max_steps

    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Returns ``among_GROUP_SEAT`` and ``among_GROUP_SEAT_se``."""
        result = {}
        for name, group in self.groups.items():
            for seat in self.seats:
                table = list(group)
                table[seat] = agents[seat]
                total = arena.play(table, self.games, seed, self.max_steps)[:, seat]
                result[f"among_{name}_{seat}"] = float(total.mean())
                result[f"among_{name}_{seat}_se"] = float(total.std() / self.games**0.5)
        return result
