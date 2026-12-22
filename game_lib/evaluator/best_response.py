"""Learned distance from equilibrium."""

from collections.abc import Callable, Sequence

import torch

from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_evaluator import BaseEvaluator
from game_lib.core.base_method import BaseMethod
from game_lib.core.random import derive


class BestResponseEvaluator(BaseEvaluator):
    """Trains newcomers against the frozen others and reports what the best one gains.

    For games too large for ``NashConvEvaluator`` or ``CCEEvaluator``. The gain
    is a lower bound: a better learner might find more. Newcomer and incumbent
    are compared on the same luck. If there are several newcomers, the best is
    chosen on other games than the ones it is judged by, so that luck in the
    choice does not count as gain.

    Args:
        method_fns: Each makes a fresh learner, e.g. ``[lambda: PPO(...), lambda: DeepCFR(...)]``.
            Use ``lambda: Frozen(rule)`` for a newcomer that need not learn.
        seats: Seats to challenge, one at a time.
        rounds: Rounds a newcomer learns.
        games: Test games.
        max_steps: Longest test game.
        play: ``"average"``: distance from a Nash equilibrium; ``"together"``: from a coarse
            correlated one (the others go on playing the rounds of training together);
            ``"newest"``: how exploitable the newest policy is.
    """

    def __init__(
        self,
        method_fns: Sequence[Callable[[], BaseMethod]],
        seats: Sequence[int],
        rounds: int = 20,
        games: int = 2000,
        max_steps: int | None = None,
        play: str = "average",
    ) -> None:
        self.method_fns, self.seats, self.rounds = method_fns, seats, rounds
        self.games, self.max_steps, self.play = games, max_steps, play

    def _trained(
        self,
        method: BaseMethod,
        arena: Arena,
        agents: Sequence[BaseAgent],
        seat: int,
        seed: int,
    ) -> list[BaseAgent]:
        """Lets a newcomer learn; returns all agents with the newcomer in its seat."""
        table = list(agents)
        for number in range(self.rounds if method.learns else 0):
            table[seat] = method.acting()
            learning = derive(seed, number)
            batch, _ = method.collect(arena, table, [seat], learning)
            method.update(batch, learning)
        table[seat] = method.result()
        return table

    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Returns ``gain_SEAT``, ``gain_SEAT_se`` and, of several, who it was (``best_SEAT``)."""

        def play(table: Sequence[BaseAgent], purpose: int) -> torch.Tensor:
            return arena.play(table, self.games, derive(seed, purpose), self.max_steps)

        before, result = play(agents, -1), {}
        for seat in self.seats:
            tables = [
                self._trained(method_fn(), arena, agents, seat, derive(seed, seat, number))
                for number, method_fn in enumerate(self.method_fns)
            ]
            best = 0
            if len(tables) > 1:
                trials = [float(play(table, -2)[:, seat].mean()) for table in tables]
                best = trials.index(max(trials))
                result[f"best_{seat}"] = best
            gain = play(tables[best], -1)[:, seat] - before[:, seat]
            result[f"gain_{seat}"] = float(gain.mean())
            result[f"gain_{seat}_se"] = float(gain.std() / self.games**0.5)
        return result
