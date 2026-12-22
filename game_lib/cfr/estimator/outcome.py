"""Outcome sampling."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from game_lib.cfr.estimator.base import BaseEstimator, explored, regrets
from game_lib.cfr.value.base import BaseValue
from game_lib.core.arena import Arena, Decision
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import Batch, Metrics
from game_lib.core.random import derive


@dataclass
class _Step:
    """One step of all games that were still going on.

    Attributes:
        decision: What was chosen.
        chances: What the learner drew with, shape ``[N, size]``.
        reach: How likely the learner's own draws were to lead here, shape ``[N]``.
        history: Description of the games, shape ``[N, F]``; ``None`` without a baseline.
        guess: The baseline's values, shape ``[N, P, size]``.
        reward: The learner's reward, shape ``[N]``.
        going: Games that went on, shape ``[K]``.
    """

    decision: Decision
    chances: torch.Tensor
    reach: torch.Tensor
    history: torch.Tensor | None
    guess: torch.Tensor
    reward: torch.Tensor
    going: torch.Tensor


class OutcomeSampling(BaseEstimator):
    """Plays every game once and corrects for what was not tried (Lanctot et al. 2009).

    The cost of a game does not depend on the number of options or decisions,
    but the corrections make the estimates noisy. A baseline takes most of the
    noise out without making them wrong on average (VR-MCCFR, Schmid et al.
    2019; with a network it is the estimator of DREAM, Steinberger et al. 2020):
    only the difference between what happened and what the baseline expected is
    corrected, and the luck of the other players' choices is subtracted.

    Args:
        explore: How often the learner draws evenly instead of by its policy. Must be above 0
            unless its policy always tries everything.
        baseline: What to expect after every option. It learns from the same games, for the
            next round.
    """

    def __init__(self, explore: float = 0.6, baseline: BaseValue | None = None) -> None:
        self.explore, self.baseline = explore, baseline

    def estimate(
        self, arena: Arena, agents: Sequence[BaseAgent], seat: int, games: int, seed: int
    ) -> tuple[Batch, Metrics]:
        """See ``BaseEstimator``."""
        samples, lessons = [], []
        ahead = torch.zeros(0, device=arena.device)  # what the learner's policy gets from here on
        for step in reversed(self._play(arena, agents, seat, games, seed)):
            rest = step.reward.clone()
            rest[step.going] += ahead
            sample, lesson, ahead = self._look_back(arena, seat, step, rest)
            samples.append(sample)
            lessons.append(lesson)
        join = lambda parts: {name: torch.cat([p[name] for p in parts]) for name in parts[0]}
        batch = join(samples)
        metrics = {"label_spread": float(batch["regret"][batch["legal"]].std())}
        if self.baseline is not None:
            # Only now: a baseline that has seen these games would no longer be independent.
            metrics |= self.baseline.learn(join(lessons), seat, derive(seed, 1))
        return batch, metrics

    def _play(
        self, arena: Arena, agents: Sequence[BaseAgent], seat: int, games: int, seed: int
    ) -> list[_Step]:
        """Plays the games, the learner exploring."""
        game, space = arena.simulator, arena.simulator.action_space
        table = arena.deal(agents, games, seed)
        reach = torch.ones(games, device=arena.device)
        steps = []
        while len(table):
            decision = arena.decide(table, agents)
            mine = decision.active[:, seat]
            chances, action = explored(space, table, decision, seat, self.explore)
            decision.action[mine, seat] = action[mine]
            history, guess = None, torch.zeros_like(decision.policy)
            if self.baseline is not None:
                history = game.privileged(table.state).float()
                flat = game.num_players * space.size
                guess = self.baseline.options(history, seat, flat).view(guess.shape)
            table, reward = arena.advance(table, decision.action, decision.memory, consume=True)
            going = (~game.done(table.state)).nonzero()[:, 0]
            steps.append(_Step(decision, chances, reach, history, guess, reward[:, seat], going))
            drawn = chances.gather(-1, space.flat(decision.action[:, seat])).prod(-1)
            reach = torch.where(mine, reach * drawn, reach)[going]
            table = table[going]
        return steps

    def _look_back(
        self, arena: Arena, seat: int, step: _Step, rest: torch.Tensor
    ) -> tuple[Batch, Batch, torch.Tensor]:
        """Estimates what every option was worth at one step.

        Args:
            arena: The game.
            seat: The learner.
            step: What happened.
            rest: Estimate of what followed the choices that were made, shape ``[N]``.

        Returns:
            Samples for the learner, targets for the baseline, and the estimate of what the
            learner's policy gets from this step on.
        """
        space, decision = arena.simulator.action_space, step.decision
        taken = space.flat(decision.action)  # [N, P, dims]
        legal, policy = decision.legal[:, seat], decision.policy[:, seat]
        mine, others = decision.active[:, seat], decision.active.clone()
        others[:, seat] = False

        # How much better than on average the others' choices were for the learner.
        expected = space.per_head(step.guess * decision.policy)
        luck = (step.guess - expected).gather(-1, taken) * others[..., None]  # [N, P, dims]
        rest = rest - luck.sum((1, 2))

        # The learner's own choice. The baseline expects its heads to add up: the value of its
        # policy, plus what each drawn option is better than the head's average.
        own = taken[:, seat]
        better = step.guess[:, seat] - expected[:, seat]
        usual = (step.guess[:, seat] * policy).sum(-1, keepdim=True) / space.dims
        surprise = rest - usual[:, 0] - better.gather(-1, own).sum(-1)
        # Every head is judged as if the learner's other heads had followed its policy.
        drawn = step.chances.gather(-1, own).clamp(min=1e-30)
        ratio = policy.gather(-1, own) / drawn  # [N, dims]
        heads = range(space.dims)
        apart = [ratio[:, [k for k in heads if k != head]].prod(-1) for head in heads]
        correction = torch.stack(apart, -1) * surprise[:, None]  # [N, dims]
        values = (usual + better).scatter_add(-1, own, correction / drawn) * legal
        ahead = torch.where(mine, (values * policy).sum(-1) / space.dims, rest)

        sample = {
            "observation": decision.observation[mine, seat],
            "legal": legal[mine],
            "regret": regrets(space, values, policy, legal)[mine],
            "weight": 1 / step.reach[mine],
        }
        if step.history is None:
            return sample, {}, ahead
        after = ahead[:, None, None] + luck  # given one choice of another player
        after[:, seat] = (usual + better).gather(-1, own) + correction
        target = torch.zeros_like(step.guess).scatter(-1, taken, after)
        counts = torch.zeros_like(decision.legal).scatter(-1, taken, True)
        counts &= decision.active[..., None]
        lesson = {
            "inputs": step.history,
            "target": target.flatten(1),
            "counts": counts.flatten(1),
            "weight": torch.ones(len(rest), device=rest.device),
        }
        return sample, lesson, ahead

    def state_dict(self) -> dict:
        """The baseline."""
        return {} if self.baseline is None else self.baseline.state_dict()

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        if self.baseline is not None:
            self.baseline.load_state_dict(state)
