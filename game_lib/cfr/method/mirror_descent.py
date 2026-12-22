"""Online mirror descent."""

from collections.abc import Callable

import torch

from game_lib.cfr.method.deep import DeepCFR
from game_lib.core.base_agent import BaseAgent


class OnlineMirrorDescent(DeepCFR):
    """Softmax of the sum of all rounds' regrets instead of regret matching.

    Everything else is ``DeepCFR``. The newest policy is the result; there is no
    average. The rule is that of Lauriere et al. (2022, section 2.3), who use it for
    mean-field games; their deep version learns from transitions instead.

    Args:
        temperature: Larger changes more slowly and stays more random.
        **settings: As for ``DeepCFR``; rounds are weighted equally.
    """

    def __init__(self, temperature: float = 1.0, **settings: object) -> None:
        super().__init__(weight=lambda t: 1.0, **settings)
        self.temperature = temperature

    def head(self, version: int) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """The network has learned the mean over the rounds; their sum is ``version`` times that."""
        factor = version / self.temperature
        return lambda outputs, legal: self.space.distribution(outputs * factor, legal)

    def result(self) -> BaseAgent:
        """The newest version."""
        return self.acting()
