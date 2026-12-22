"""One-step branches with rollouts."""

from collections.abc import Callable, Sequence

import torch

from game_lib.agent.mixture import ExploringAgent
from game_lib.cfr.estimator.base import BaseEstimator, regrets
from game_lib.core.arena import Arena, Table, Until
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import Batch, Metrics
from game_lib.core.random import EXPLORE, derive, stream
from game_lib.core.state import State


class Rollout(BaseEstimator):
    """Copies a game at random decisions, tries every option once, and plays on.

    All copies of a decision meet the same luck, so their difference shows the
    option and not the noise. Only one step is branched, which keeps long games
    affordable.

    A decision is met as often as the learner itself plays there, and the
    weights do not correct for it: in long games the correction would be larger
    than the regrets.

    Args:
        share: Chance that a decision on the way is measured.
        horizon: Steps each copy is played. ``None``: to the end, or until ``until``.
        until: Ends single copies, e.g. ``lambda now, start: now.time - start.time >= 10``.
        valuation: ``state -> [N, P]``: what the seats still hold when a copy is cut off
            before the end of the game, e.g. an estimate of the rest. Default: nothing.
        futures: How many different futures every option is played in. With two or more, the
            log also says how much of a label is signal (``signal_share``).
        explore: Share of random actions of the learner on the way to the decisions, never in
            the copies.
        max_steps: Longest way. ``None``: to the end of the game.
        chunk: Decisions evaluated at once. Up to ``8 * chunk`` copies are in memory together,
            twice if ``until`` is used, so lower it for games with large states.
    """

    def __init__(
        self,
        share: float = 0.2,
        horizon: int | None = None,
        until: Until | None = None,
        valuation: Callable[[State], torch.Tensor] | None = None,
        futures: int = 1,
        explore: float = 0.0,
        max_steps: int | None = None,
        chunk: int = 4096,
    ) -> None:
        self.share, self.horizon, self.until, self.valuation = share, horizon, until, valuation
        self.futures, self.explore = futures, explore
        self.max_steps, self.chunk = max_steps, chunk

    def estimate(
        self, arena: Arena, agents: Sequence[BaseAgent], seat: int, games: int, seed: int
    ) -> tuple[Batch, Metrics]:
        """See ``BaseEstimator``."""
        space = arena.simulator.action_space
        way = list(agents)
        way[seat] = ExploringAgent(agents[seat], space, self.explore)
        waiting: list[Table] = []
        samples: list[Batch] = []

        def choose(table: Table, rows: torch.Tensor) -> None:
            """Sets decisions aside, and measures them once there are enough."""
            coin = stream(table.state.seed[rows], table.state.clock[rows], EXPLORE)()[:, 0]
            chosen = table[rows[coin < self.share]]
            mine = arena.simulator.active(chosen.state)[:, seat]
            if mine.any():
                waiting.append(chosen if mine.all() else chosen[mine.nonzero()[:, 0]])
            if sum(len(part) for part in waiting) >= self.chunk:
                samples.append(self._measure(arena, agents, seat, Table.cat(waiting)))
                waiting.clear()

        table = arena.deal(way, games, seed)
        choose(table, (~arena.simulator.done(table.state)).nonzero()[:, 0])
        for turn in arena.run(table, way, self.max_steps, consume=True):
            choose(turn.after, (~turn.ended).nonzero()[:, 0])
        if waiting:
            samples.append(self._measure(arena, agents, seat, Table.cat(waiting)))
        batch = {name: torch.cat([part[name] for part in samples]) for name in samples[0]}
        return batch, self._quality(batch.pop("each"), batch["legal"])

    def _measure(
        self, arena: Arena, agents: Sequence[BaseAgent], seat: int, table: Table
    ) -> Batch:
        """Measures every option at the given decisions."""
        space = arena.simulator.action_space
        each = []
        for future in range(self.futures):
            state = arena.simulator.reseed(table.state, derive(EXPLORE, future))
            start = Table(state, table.memory)
            decision = arena.decide(start, agents)
            legal, policy = decision.legal[:, seat], decision.policy[:, seat]
            row, option, action = space.alternatives(decision.action[:, seat], legal)
            values = torch.zeros(legal.shape, device=legal.device)
            for part in torch.arange(len(row), device=row.device).split(8 * self.chunk):
                values[row[part], option[part]] = self._play(
                    arena, agents, seat, start[row[part]], action[part]
                )
            each.append(regrets(space, values, policy, legal))
        stacked = torch.stack(each, 1)  # [M, futures, size]
        return {
            "observation": decision.observation[:, seat],
            "legal": legal,
            "regret": stacked.mean(1),
            "weight": torch.ones(len(legal), device=legal.device),
            "each": stacked,
        }

    def _play(
        self,
        arena: Arena,
        agents: Sequence[BaseAgent],
        seat: int,
        table: Table,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Plays the copies on and returns what ``seat`` got, shape ``[K]``."""
        total = torch.zeros(len(table), device=action.device)
        run = arena.run(table, agents, self.horizon, self.until, (seat, action), consume=True)
        for turn in run:
            total[turn.rows] += turn.reward[:, seat]
            cut = (turn.ended & ~turn.done).nonzero()[:, 0]
            if self.valuation is not None and len(cut):
                total[turn.rows[cut]] += self.valuation(turn.after.state[cut])[:, seat]
        return total

    def _quality(self, each: torch.Tensor, legal: torch.Tensor) -> Metrics:
        """How large labels are, and which share of their variance repeats in another future."""
        first = each[:, 0][legal]
        metrics = {"label_spread": float(first.std())}
        if self.futures > 1:
            pair = torch.stack([first, each[:, 1][legal]])
            metrics["signal_share"] = float(torch.corrcoef(pair)[0, 1])
        return metrics
