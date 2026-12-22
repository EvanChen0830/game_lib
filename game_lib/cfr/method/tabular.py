"""Exact counterfactual regret minimisation, one table row per information set."""

from collections.abc import Callable, Sequence

import torch

from game_lib.agent.tabular import TabularAgent
from game_lib.cfr import formulas
from game_lib.cfr.formulas import Accumulate
from game_lib.cfr.matching import regret_matching
from game_lib.cfr.tree import GameTree
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import BaseMethod, Batch, Metrics


class TabularCFR(BaseMethod):
    """CFR on a game small enough to write out.

    The variants of CFR differ in three formulas, which are the arguments; a
    subclass is a set of formulas with a name (``cfr/formulas.py``).

    Args:
        tree: The game.
        accumulate: ``(total, new, round) -> total``: how regrets add up.
        weight: ``round -> weight`` of that round's strategy in the average.
        preview: ``(total, new, round) -> regrets`` that the next strategy is matched to.
    """

    def __init__(
        self,
        tree: GameTree,
        accumulate: Accumulate = lambda total, new, t: total + new,
        weight: Callable[[int], float] = lambda t: 1.0,
        preview: Accumulate = lambda total, new, t: total,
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
        regret = self.preview(self.regret, self.latest, self.round)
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
    """CFR+; see ``formulas.plus``."""

    def __init__(self, tree: GameTree) -> None:
        super().__init__(tree, **formulas.plus())


class LinearCFR(TabularCFR):
    """Linear CFR; see ``formulas.linear``."""

    def __init__(self, tree: GameTree) -> None:
        super().__init__(tree, **formulas.linear())


class DiscountedCFR(TabularCFR):
    """DCFR; see ``formulas.discounted``."""

    def __init__(
        self, tree: GameTree, alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0
    ) -> None:
        super().__init__(tree, **formulas.discounted(alpha, beta, gamma))


class PredictiveCFRPlus(TabularCFR):
    """PCFR+; see ``formulas.predictive_plus``."""

    def __init__(self, tree: GameTree) -> None:
        super().__init__(tree, **formulas.predictive_plus())


class DiscountedCFRPlus(TabularCFR):
    """DCFR+; see ``formulas.discounted_plus``."""

    def __init__(self, tree: GameTree, alpha: float = 1.5, gamma: float = 4.0) -> None:
        super().__init__(tree, **formulas.discounted_plus(alpha, gamma))


class PredictiveDiscountedCFRPlus(TabularCFR):
    """PDCFR+; see ``formulas.predictive_discounted_plus``."""

    def __init__(self, tree: GameTree, alpha: float = 2.3, gamma: float = 5.0) -> None:
        super().__init__(tree, **formulas.predictive_discounted_plus(alpha, gamma))
