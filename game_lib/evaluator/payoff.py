"""What agents earn."""

from collections.abc import Sequence

from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_evaluator import BaseEvaluator


class PayoffEvaluator(BaseEvaluator):
    """Mean utility per game of every seat, with its standard error.

    Args:
        games: Test games.
        max_steps: Longest game.
    """

    def __init__(self, games: int = 1000, max_steps: int | None = None) -> None:
        self.games, self.max_steps = games, max_steps

    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Plays test games; keys are ``payoff_SEAT`` and ``payoff_SEAT_se``."""
        total = arena.play(agents, self.games, seed, self.max_steps)
        mean, error = total.mean(0), total.std(0) / self.games**0.5
        result = {}
        for seat in range(total.shape[1]):
            result[f"payoff_{seat}"] = float(mean[seat])
            result[f"payoff_{seat}_se"] = float(error[seat])
        return result
