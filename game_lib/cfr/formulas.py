"""The three formulas in which the variants of CFR differ.

Every function here returns them by name, ready to be passed on:
``TabularCFR(tree, **discounted())`` or ``MonteCarloCFR(space, estimator, **linear())``.
Write your own as a dictionary of lambdas; formulas that are left out keep
their defaults, which are those of plain CFR.

* ``accumulate``: ``(total, new, round) -> total``: how regrets add up.
* ``weight``: ``round -> weight`` of that round's strategy in the average.
* ``preview``: ``(total, new, round) -> regrets`` that the next strategy is matched to.
"""

from collections.abc import Callable

import torch

Accumulate = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
Formulas = dict[str, Callable]


def kept(t: int, power: float) -> float:
    """Share of a total that is still there after round ``t``: ``t^power / (t^power + 1)``."""
    return t**power / (t**power + 1)


def plus() -> Formulas:
    """CFR+: forgets negative totals and weights strategies by round (Tammelin 2014)."""
    return {
        "accumulate": lambda total, new, t: (total + new).clamp(min=0),
        "weight": lambda t: t,
    }


def linear() -> Formulas:
    """Linear CFR: weights regrets and strategies by round (Brown and Sandholm 2019)."""
    return {"accumulate": lambda total, new, t: total + t * new, "weight": lambda t: t}


def discounted(alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0) -> Formulas:
    """DCFR: discounts old regrets, by sign (Brown and Sandholm 2019).

    Args:
        alpha: Positive totals are multiplied by ``t^alpha / (t^alpha + 1)``.
        beta: The same for negative totals.
        gamma: Strategies are weighted by ``t^gamma``.
    """

    def accumulate(total: torch.Tensor, new: torch.Tensor, t: int) -> torch.Tensor:
        return torch.where(total > 0, total * kept(t - 1, alpha), total * kept(t - 1, beta)) + new

    return {"accumulate": accumulate, "weight": lambda t: t**gamma}


def predictive_plus() -> Formulas:
    """PCFR+: CFR+ that expects the last regrets to come once more (Farina et al. 2021)."""
    return {
        "accumulate": lambda total, new, t: (total + new).clamp(min=0),
        "weight": lambda t: t**2,
        "preview": lambda total, new, t: total + new,
    }


def discounted_plus(alpha: float = 1.5, gamma: float = 4.0) -> Formulas:
    """DCFR+: discounts old regrets and forgets negative totals (Xu et al. 2024).

    Args:
        alpha: Totals are multiplied by ``t^alpha / (t^alpha + 1)``.
        gamma: Strategies are weighted by ``t^gamma``.
    """
    return {
        "accumulate": lambda total, new, t: (total * kept(t - 1, alpha) + new).clamp(min=0),
        "weight": lambda t: t**gamma,
    }


def predictive_discounted_plus(alpha: float = 2.3, gamma: float = 5.0) -> Formulas:
    """PDCFR+: DCFR+ that expects the last regrets to come once more (Xu et al. 2024).

    Args:
        alpha: As for ``discounted_plus``.
        gamma: As for ``discounted_plus``.
    """
    return {
        **discounted_plus(alpha, gamma),
        "preview": lambda total, new, t: total * kept(t, alpha) + new,
    }
