"""External sampling."""

from collections.abc import Sequence

import torch

from game_lib.cfr.estimator.base import BaseEstimator, regrets
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import Batch, Metrics


class ExternalSampling(BaseEstimator):
    """Tries all actions at every decision of the learner, to the end of the game.

    Nature and the other seats are sampled (Lanctot et al. 2009; the sampling of
    Deep CFR, Brown et al. 2019). The estimate is unbiased, but the number of
    branches multiplies at every decision, so it is for games in which a seat
    decides only a few times. Use ``Rollout`` for long games.
    """

    def estimate(
        self, arena: Arena, agents: Sequence[BaseAgent], seat: int, games: int, seed: int
    ) -> tuple[Batch, Metrics]:
        """See ``BaseEstimator``."""
        space, table = arena.simulator.action_space, arena.deal(agents, games, seed)
        steps, branches = [], 0
        while len(table):
            decision = arena.decide(table, agents)
            mine = decision.active[:, seat]
            legal = decision.legal[:, seat] & mine[:, None]
            row, option, action = space.alternatives(decision.action[:, seat], legal)
            other = (~mine).nonzero()[:, 0]  # not the learner's turn: one continuation
            parent = torch.cat([row, other])
            option = torch.cat([option, torch.full_like(other, -1)])
            played = decision.action[parent]
            played[: len(row), seat] = action
            memory = [part[parent] for part in decision.memory]
            after, reward = arena.advance(table[parent], played, memory)
            going = (~arena.simulator.done(after.state)).nonzero()[:, 0]
            steps.append((decision, mine, legal, parent, option, reward[:, seat], going))
            branches += len(parent)
            table = after[going]

        samples, below = [], torch.zeros(0, device=arena.device)
        for decision, mine, legal, parent, option, reward, going in reversed(steps):
            total = reward.clone()
            total[going] += below
            tried = option >= 0
            values = torch.zeros(legal.shape, device=total.device)
            values[parent[tried], option[tried]] = total[tried]
            policy = decision.policy[:, seat]
            below = (values * policy).sum(-1) / space.dims  # every head gives one estimate
            below[parent[~tried]] = total[~tried]
            samples.append({
                "observation": decision.observation[mine, seat],
                "legal": legal[mine],
                "regret": regrets(space, values, policy, legal)[mine],
                "weight": torch.ones(int(mine.sum()), device=total.device),
            })
        batch = {name: torch.cat([part[name] for part in samples]) for name in samples[0]}
        return batch, {"branches": branches}
