"""Regrets read off a learned value."""

from collections.abc import Sequence

import torch

from game_lib.cfr.estimator.base import BaseEstimator, explored, regrets
from game_lib.cfr.estimator.outcome import OutcomeSampling
from game_lib.cfr.value.base import BaseValue
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import Batch, Metrics
from game_lib.core.random import derive


class ValueSampling(BaseEstimator):
    """Learns what every option is worth and compares the answers (McAleer et al. 2023).

    First some games teach the value; then, in other games, the learner plays
    at random and the regrets of all options are read off the value. As the
    learner's random play is the same in every round, nothing has to be
    corrected for it, and labels stay as small as the payoffs, however long the
    game. The price: the regrets are only as right as the value.

    Args:
        value: Learns the values.
        games: Games per call that teach the value.
        explore: How often the learner draws evenly in those games. The authors use .01; more
            makes the values of options it rarely plays more accurate.
    """

    def __init__(self, value: BaseValue, games: int = 1024, explore: float = 0.5) -> None:
        self.value, self.games = value, games
        self.lessons = OutcomeSampling(explore, value)

    def estimate(
        self, arena: Arena, agents: Sequence[BaseAgent], seat: int, games: int, seed: int
    ) -> tuple[Batch, Metrics]:
        """See ``BaseEstimator``."""
        game, space = arena.simulator, arena.simulator.action_space
        _, metrics = self.lessons.estimate(arena, agents, seat, self.games, derive(seed, 1))
        table = arena.deal(agents, games, derive(seed, 2))
        samples = []
        while len(table):
            decision = arena.decide(table, agents)
            mine = decision.active[:, seat].nonzero()[:, 0]
            if len(mine):
                flat = game.num_players * space.size
                history = game.privileged(table.state)[mine].float()
                values = self.value.options(history, seat, flat)
                values = values.view(len(mine), game.num_players, space.size)[:, seat]
                legal, policy = decision.legal[mine, seat], decision.policy[mine, seat]
                samples.append({
                    "observation": decision.observation[mine, seat],
                    "legal": legal,
                    "regret": regrets(space, values, policy, legal),
                    "weight": torch.ones(len(mine), device=values.device),
                })
                _, action = explored(space, table, decision, seat, share=1.0)
                decision.action[mine, seat] = action[mine]
            table, _ = arena.advance(table, decision.action, decision.memory, consume=True)
            table = table[(~game.done(table.state)).nonzero()[:, 0]]
        batch = {name: torch.cat([part[name] for part in samples]) for name in samples[0]}
        return batch, {**metrics, "label_spread": float(batch["regret"][batch["legal"]].std())}

    def state_dict(self) -> dict:
        """The value."""
        return self.value.state_dict()

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.value.load_state_dict(state)
