"""Playing: agents in seats, games in batches."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_simulator import BaseSimulator
from game_lib.core.random import ACTION, MEMORY, TOGETHER, stream
from game_lib.core.state import State

Utility = Callable[[torch.Tensor, State, State], torch.Tensor]
"""``(reward [N, P], state before, state after) -> utility [N, P]``."""

Until = Callable[[State, State], torch.Tensor]
"""``(state now, state at the start) -> stop [N]``."""


@dataclass
class Table:
    """Games in progress: their states, and what the agent in every seat remembers."""

    state: State
    memory: list[State]

    def __len__(self) -> int:
        return len(self.state)

    def __getitem__(self, rows: torch.Tensor) -> "Table":
        return Table(self.state[rows], [memory[rows] for memory in self.memory])

    def keep_(self, order: torch.Tensor) -> "Table":
        """Like ``table[order]``, but reuses the memory of the states; see ``State.keep_``."""
        return Table(self.state.keep_(order), [memory[order] for memory in self.memory])

    @staticmethod
    def cat(tables: Sequence["Table"]) -> "Table":
        """Joins batches played by the same agents."""
        memory = [State.cat(parts) for parts in zip(*(t.memory for t in tables), strict=True)]
        return Table(State.cat([table.state for table in tables]), memory)


@dataclass
class Decision:
    """What every seat saw and chose in ``N`` games.

    Attributes:
        observation: Shape ``[N, P, observation_size]``.
        active: Seats that decided, shape ``[N, P]``.
        legal: Shape ``[N, P, size]``.
        policy: Shape ``[N, P, size]``; zeros for seats that did not decide.
        action: Shape ``[N, P, dims]``.
        memory: Memory of every seat after deciding.
    """

    observation: torch.Tensor
    active: torch.Tensor
    legal: torch.Tensor
    policy: torch.Tensor
    action: torch.Tensor
    memory: list[State]


@dataclass
class Turn:
    """One step of the games of a run that were still going on.

    Attributes:
        rows: Which games of the run these are, shape ``[M]``.
        before: The games before the step; ``None`` if the run consumes its games.
        decision: What was chosen.
        after: The games after the step.
        reward: Utility of every seat in this step, shape ``[M, P]``.
        done: Games that are over, shape ``[M]``.
        ended: Games not played further in this run (over, or stopped), shape ``[M]``.
    """

    rows: torch.Tensor
    before: Table | None
    decision: Decision
    after: Table
    reward: torch.Tensor
    done: torch.Tensor
    ended: torch.Tensor


def _close_gaps(ended: torch.Tensor) -> torch.Tensor:
    """Which game goes to every place if the last games fill the places of the ended ones."""
    left = int((~ended).sum())
    order = torch.arange(left, device=ended.device)
    order[ended[:left]] = left + (~ended[left:]).nonzero()[:, 0]
    return order


class Arena:
    """Lets agents play a simulator.

    Args:
        simulator: Rules of the game.
        utility: What a seat really wants, per seat; seats that are not listed want the
            game's reward. ``{0: lambda reward, before, after: reward.sum(1, keepdim=True)
            .expand_as(reward)}`` makes seat 0 care for everybody without touching the game.
        device: Where the games live.
    """

    def __init__(
        self,
        simulator: BaseSimulator,
        utility: Mapping[int, Utility] | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.simulator, self.utility, self.device = simulator, dict(utility or {}), device

    def deal(self, agents: Sequence[BaseAgent], games: int, seed: int) -> Table:
        """Starts games.

        Args:
            agents: The agent of every seat.
            games: Number of games.
            seed: Seed of the batch.
        """
        state = self.simulator.reset(games, seed, self.device)
        names = [TOGETHER if a.together else MEMORY + 16 * s for s, a in enumerate(agents)]
        memory = [
            agent.begin(stream(state.seed, state.clock, name))
            for agent, name in zip(agents, names, strict=True)
        ]
        return Table(state, memory)

    def decide(self, table: Table, agents: Sequence[BaseAgent]) -> Decision:
        """Asks the active seats for their choices; seats with the same agent are asked together."""
        game, state = self.simulator, table.state
        space = game.action_space
        observation, active, legal = game.observe(state), game.active(state), game.legal(state)
        policy = torch.zeros(legal.shape, device=legal.device)
        memory = list(table.memory)
        for agent in {id(agent): agent for agent in agents}.values():
            seats = [seat for seat, other in enumerate(agents) if other is agent]
            rows = [active[:, seat].nonzero()[:, 0] for seat in seats]
            counts = [len(part) for part in rows]
            if not sum(counts):
                continue
            who = torch.cat([torch.full_like(r, s) for r, s in zip(rows, seats, strict=True)])
            where = torch.cat(rows)
            kept = State.cat([memory[s][r] for s, r in zip(seats, rows, strict=True)])
            chosen, kept = agent.policy(observation[where, who], legal[where, who], kept)
            policy[where, who] = chosen.to(policy.dtype)
            places = torch.arange(len(where), device=where.device).split(counts)
            for seat, part, place in zip(seats, rows, places, strict=True):
                memory[seat] = memory[seat].put(part, kept[place])
        numbers = stream(state.seed, state.clock, ACTION)(game.num_players * space.dims)
        action = space.sample(policy, numbers.view(len(state), game.num_players, space.dims))
        return Decision(observation, active, legal, policy, action, memory)

    def advance(
        self, table: Table, action: torch.Tensor, memory: list[State], consume: bool = False
    ) -> tuple[Table, torch.Tensor]:
        """Plays one step and pays every seat in its own utility.

        Args:
            table: Unfinished games.
            action: Shape ``[N, P, dims]``.
            memory: Memory of every seat after deciding.
            consume: Nobody needs ``table`` any more, so its states may be overwritten.

        Returns:
            The games after the step, and utilities of shape ``[N, P]``.
        """
        after, reward = self.simulator.step(table.state, action, consume and not self.utility)
        paid = reward.clone()
        for seat, utility in self.utility.items():
            paid[:, seat] = utility(reward, table.state, after)[:, seat]
        return Table(after, memory), paid

    def run(
        self,
        table: Table,
        agents: Sequence[BaseAgent],
        max_steps: int | None = None,
        until: Until | None = None,
        force: tuple[int, torch.Tensor] | None = None,
        consume: bool = False,
    ) -> Iterator[Turn]:
        """Plays on, one ``Turn`` at a time, dropping games as they end.

        Args:
            table: Games to continue; finished ones are skipped.
            agents: The agent of every seat.
            max_steps: Stop after this many steps. ``None``: play to the end.
            until: Stops single games early, e.g. after some seconds of simulated time.
            force: ``(seat, actions [N, dims])`` for the first step only.
            consume: The caller needs neither ``table`` nor ``turn.before``, and is finished
                with a turn when it asks for the next one. Games of an ``in_place`` simulator
                are then never copied, which is much faster if their states are large.

        Yields:
            The steps, in order.
        """
        reuse = consume and self.simulator.in_place and not self.utility
        rows, step = torch.arange(len(table), device=table.state.device), 0
        over = self.simulator.done(table.state)
        if over.any():
            rows = (~over).nonzero()[:, 0]
            table = table[rows]
        start = table.state
        if reuse and until is not None:
            start = start.clone()
        while len(rows) and step != max_steps:
            decision = self.decide(table, agents)
            if force is not None and step == 0:
                decision.action[:, force[0]] = force[1][rows]
            after, reward = self.advance(table, decision.action, decision.memory, reuse)
            step += 1
            done = self.simulator.done(after.state)
            ended = done if until is None else done | until(after.state, start)
            if step == max_steps:
                ended = torch.ones_like(done)
            before = None if consume else table
            yield Turn(rows, before, decision, after, reward, done, ended)
            table = after
            if not ended.any():
                continue
            if reuse:
                order = _close_gaps(ended)
                table = after.keep_(order)
                start = start.keep_(order) if until is not None else start
            else:
                order = (~ended).nonzero()[:, 0]
                start, table = start[order], after[order]
            rows = rows[order]

    def play(
        self, agents: Sequence[BaseAgent], games: int, seed: int, max_steps: int | None = None
    ) -> torch.Tensor:
        """Plays new games and adds up the utilities.

        Two calls with the same seed deal the same luck, so agents can be compared in pairs.

        Returns:
            Total utility per game and seat, shape ``[games, P]``.
        """
        shape = (games, self.simulator.num_players)
        total = torch.zeros(shape, dtype=torch.float64, device=self.device)
        for turn in self.run(self.deal(agents, games, seed), agents, max_steps, consume=True):
            total[turn.rows] += turn.reward
        return total
