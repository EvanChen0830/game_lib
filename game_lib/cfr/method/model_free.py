"""Deep CFR that never tries several actions in one game.

``DeepCFR`` with ``ExternalSampling`` has to return to every decision of the
learner. The methods here play each game once, so they also fit games that
cannot be copied, and long ones. They differ in what keeps the noise low.
"""

from collections.abc import Callable

from game_lib.cfr.estimator.outcome import OutcomeSampling
from game_lib.cfr.estimator.value import ValueSampling
from game_lib.cfr.method.deep import DeepCFR
from game_lib.cfr.value.network import NetworkValue
from game_lib.core.base_model import BaseModel
from game_lib.core.space import Discrete


def _shared(settings: dict[str, object]) -> dict[str, object]:
    """The settings that both networks of a method are fitted with."""
    names = ("steps", "batch_size", "optimizer_fn", "device")
    return {name: settings[name] for name in names if name in settings}


class DREAM(DeepCFR):
    """Outcome sampling with a learned baseline (Steinberger et al. 2020).

    Unbiased, however bad the baseline is; but samples count by one over the
    chance of the learner's own draws, which grows with every decision.

    Args:
        space: The game's action space.
        model_fn: As for ``DeepCFR``.
        value_fn: Makes the baseline, a network of ``NetworkValue.sizes(simulator)``.
        explore: How often the learner draws evenly.
        **settings: As for ``DeepCFR``.
    """

    def __init__(
        self,
        space: Discrete,
        model_fn: Callable[[], BaseModel],
        value_fn: Callable[[], BaseModel],
        explore: float = 0.5,
        **settings: object,
    ) -> None:
        baseline = NetworkValue(value_fn, **_shared(settings))
        super().__init__(space, model_fn, OutcomeSampling(explore, baseline), **settings)


class ESCHER(DeepCFR):
    """Regrets read off a learned value, without any correction (McAleer et al. 2023).

    Labels are as small as the payoffs, however long the game; but an error of
    the value is an error of the regrets.

    Args:
        space: The game's action space.
        model_fn: As for ``DeepCFR``.
        value_fn: Makes the value, a network of ``NetworkValue.sizes(simulator)``.
        value_games: Games per round and seat that teach the value.
        explore: As for ``ValueSampling``.
        **settings: As for ``DeepCFR``. The authors also learn the average with a network
            (``policy_fn``).
    """

    def __init__(
        self,
        space: Discrete,
        model_fn: Callable[[], BaseModel],
        value_fn: Callable[[], BaseModel],
        value_games: int = 1024,
        explore: float = 0.5,
        **settings: object,
    ) -> None:
        value = NetworkValue(value_fn, fresh=True, **_shared(settings))
        super().__init__(space, model_fn, ValueSampling(value, value_games, explore), **settings)
