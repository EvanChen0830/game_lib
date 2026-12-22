"""Exact counterfactual regret minimisation, one table row per information set."""

from collections.abc import Callable, Sequence

import torch

from game_lib.agent.tabular import TabularAgent
from game_lib.cfr.matching import regret_matching
from game_lib.cfr.tree import GameTree
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import BaseMethod, Batch, Metrics

Accumulate = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


class TabularCFR(BaseMethod):
    """CFR on a game small enough to write out.

    The variants of CFR differ in three formulas, which are the arguments; a
    subclass is a set of formulas with a name.

    Args:
        tree: The game.
        accumulate: ``(total, new, round) -> total``: how regrets add up.
        weight: ``round -> weight`` of that round's strategy in the average.
        preview: ``(total, new) -> regrets`` that the next strategy is matched to.
    """

    def __init__(
        self,
        tree: GameTree,
        accumulate: Accumulate = lambda total, new, t: total + new,
        weight: Callable[[int], float] = lambda t: 1.0,
        preview: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = lambda total, new: total,
    ) -> None:
        self.tree, self.accumulate, self.weight, self.preview = tree, accumulate, weight, preview
        self.round = 0
        self.regret = torch.zeros_like(tree.uniform())
        self.latest = torch.zeros_like(self.regret)
        self.total = torch.zeros_like(self.regret)  # strategies, weighted by round and own reach

    def collect(
        self, arena: Arena, agents: Sequence[BaseAgent], seats: Sequence[int], seed: int
    ) -> tuple[Batch, Metrics]:
        """Computes this round's regrets exactly; utilities other than the reward do not count."""
        strategy = self.tree.strategy(agents)
        mine = torch.isin(self.tree.owner, torch.tensor(list(seats)))[:, None]
        reach = self.tree.own_reach(strategy)[:, None]
        regret = self.tree.regrets(strategy) * mine
        return {"regret": regret, "played": strategy * reach * mine}, {
            "largest_regret": float(regret.max())
        }

    def update(self, batch: Batch, seed: int) -> Metrics:
        """Adds the round to the totals."""
        self.round += 1
        self.latest = batch["regret"]
        self.regret = self.accumulate(self.regret, self.latest, self.round)
        self.total = self.total + self.weight(self.round) * batch["played"]
        return {}

    def acting(self) -> TabularAgent:
        """Regret matching on the totals."""
        regret = self.preview(self.regret, self.latest)
        return self.tree.agent(regret_matching(self.tree.space, regret, self.tree.legal))

    def result(self) -> TabularAgent:
        """The average strategy, which is what converges."""
        # The average is normalised like regrets are: in proportion, and evenly where never played.
        return self.tree.agent(regret_matching(self.tree.space, self.total, self.tree.legal))

    def state_dict(self) -> dict:
        """The tables and the round."""
        return {
            "round": self.round, "regret": self.regret, "latest": self.latest, "total": self.total
        }

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.round, self.regret = state["round"], state["regret"]
        self.latest, self.total = state["latest"], state["total"]


class CFRPlus(TabularCFR):
    """Forgets negative totals and weights strategies by round (Tammelin 2014)."""

    def __init__(self, tree: GameTree) -> None:
        super().__init__(
            tree,
            accumulate=lambda total, new, t: (total + new).clamp(min=0),
            weight=lambda t: t,
        )


class LinearCFR(TabularCFR):
    """Weights regrets and strategies by round (Brown and Sandholm 2019)."""

    def __init__(self, tree: GameTree) -> None:
        super().__init__(
            tree, accumulate=lambda total, new, t: total + t * new, weight=lambda t: t
        )


class DiscountedCFR(TabularCFR):
    """Discounts old regrets, positive and negative ones differently (Brown and Sandholm 2019).

    Args:
        tree: The game.
        alpha: Positive totals are multiplied by ``t^alpha / (t^alpha + 1)``.
        beta: The same for negative totals.
        gamma: Strategies are weighted by ``t^gamma``.
    """

    def __init__(
        self, tree: GameTree, alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0
    ) -> None:
        def accumulate(total: torch.Tensor, new: torch.Tensor, t: int) -> torch.Tensor:
            keep = lambda power: (t - 1) ** power / ((t - 1) ** power + 1)
            return torch.where(total > 0, total * keep(alpha), total * keep(beta)) + new

        super().__init__(tree, accumulate, weight=lambda t: t**gamma)


class PredictiveCFRPlus(TabularCFR):
    """CFR+ that expects the last regrets to come once more (Farina et al. 2021)."""

    def __init__(self, tree: GameTree) -> None:
        super().__init__(
            tree,
            accumulate=lambda total, new, t: (total + new).clamp(min=0),
            weight=lambda t: t**2,
            preview=lambda total, new: total + new,
        )
