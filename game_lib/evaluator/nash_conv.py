"""Exact distances from equilibrium."""

from collections.abc import Sequence

import torch

from game_lib.cfr.tree import GameTree
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_evaluator import BaseEvaluator


class NashConvEvaluator(BaseEvaluator):
    """How much the seats could gain by changing alone, summed; for games with a tree.

    Any agents can be measured, however they were trained.

    Args:
        tree: The game.
        play: ``"average"`` or ``"newest"``.
    """

    def __init__(self, tree: GameTree, play: str = "average") -> None:
        self.tree, self.play = tree, play

    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Returns ``nash_conv`` in the game's reward (utilities do not count)."""
        name = "nash_conv" if self.play == "average" else f"nash_conv_{self.play}"
        return {name: self.tree.nash_conv(self.tree.strategy(agents))}


class CCEEvaluator(BaseEvaluator):
    """Distance of the rounds of training, played together, from a coarse correlated equilibrium.

    With more than two players, or payoffs that do not add up to zero, the
    average policies of CFR need not come near a Nash equilibrium; this is the
    distance that shrinks. It needs methods that keep the policies of their
    rounds (``BaseMethod.rounds``).

    Args:
        tree: The game.
    """

    play = "together"

    def __init__(self, tree: GameTree) -> None:
        self.tree = tree

    def evaluate(self, arena: Arena, agents: Sequence[BaseAgent], seed: int) -> dict[str, float]:
        """Returns ``cce_gap_SEAT``: what the seat gains by leaving, in the game's reward."""
        joint = [agent for agent in agents if agent.together]
        weights = joint[0].weights / joint[0].weights.sum()
        if not all(torch.allclose(a.weights / a.weights.sum(), weights) for a in joint):
            raise ValueError("the seats learned in different rounds and cannot draw one together")
        strategies = [
            self.tree.strategy([a.members[t] if a.together else a for a in agents])
            for t in range(len(weights))
        ]
        gaps = self.tree.cce_gaps(strategies, weights.tolist())
        return {f"cce_gap_{seat}": gap for seat, gap in enumerate(gaps)}
