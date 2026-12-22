"""Exact distance from equilibrium."""

from collections.abc import Sequence

from game_lib.cfr.tree import GameTree
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_evaluator import BaseEvaluator


class NashConvEvaluator(BaseEvaluator):
    """How much the seats could gain by changing alone, summed; for games with a tree.

    Any agents can be measured, however they were trained.

    Args:
        tree: The game.
    """

    def __init__(self, tree: GameTree) -> None:
        self.tree = tree

    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Returns ``nash_conv`` in the game's reward (utilities do not count)."""
        return {"nash_conv": self.tree.nash_conv(self.tree.strategy(agents))}
