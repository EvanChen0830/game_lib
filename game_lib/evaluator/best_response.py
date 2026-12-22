"""Learned distance from equilibrium."""

from collections.abc import Callable, Sequence

from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_evaluator import BaseEvaluator
from game_lib.core.base_method import BaseMethod
from game_lib.core.random import derive


class BestResponseEvaluator(BaseEvaluator):
    """Trains a newcomer against the frozen others and reports what it gains.

    For games too large for ``NashConvEvaluator``. The gain is a lower bound: a
    better learner might find more. Newcomer and incumbent are compared on the
    same luck.

    Args:
        method_fn: Makes a fresh learner, e.g. ``lambda: PPO(...)``.
        seats: Seats to challenge, one at a time.
        rounds: Rounds the newcomer learns.
        games: Test games.
        max_steps: Longest test game.
    """

    def __init__(
        self,
        method_fn: Callable[[], BaseMethod],
        seats: Sequence[int],
        rounds: int = 20,
        games: int = 2000,
        max_steps: int | None = None,
    ) -> None:
        self.method_fn, self.seats, self.rounds = method_fn, seats, rounds
        self.games, self.max_steps = games, max_steps

    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Returns ``gain_SEAT`` and ``gain_SEAT_se`` for every challenged seat."""
        test = derive(seed, -1)
        before = arena.play(agents, self.games, test, self.max_steps)
        result = {}
        for seat in self.seats:
            method, table = self.method_fn(), list(agents)
            for number in range(self.rounds):
                table[seat] = method.acting()
                learning = derive(seed, seat, number)
                batch, _ = method.collect(arena, table, [seat], learning)
                method.update(batch, learning)
            table[seat] = method.result()
            after = arena.play(table, self.games, test, self.max_steps)
            gain = after[:, seat] - before[:, seat]
            result[f"gain_{seat}"] = float(gain.mean())
            result[f"gain_{seat}_se"] = float(gain.std() / self.games**0.5)
        return result
