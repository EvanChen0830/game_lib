"""A whole game written out, layer by layer."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from game_lib.agent.tabular import TabularAgent, fingerprint
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_simulator import BaseTreeSimulator
from game_lib.core.random import Draw
from game_lib.core.state import State


@dataclass
class Layer:
    """Nodes at the same depth.

    Attributes:
        parent: Position of the parent in the layer above, shape ``[M]``.
        action: Option the parent's player took to get here, or -1, shape ``[M]``.
        chance: Probability that nature's part of the move led here, shape ``[M]``.
        reward: Paid on the way here, shape ``[M, P]``.
        player: Who decides here, or -1, shape ``[M]``.
        infoset: Number of the information set, or -1, shape ``[M]``.
    """

    parent: torch.Tensor
    action: torch.Tensor
    chance: torch.Tensor
    reward: torch.Tensor
    player: torch.Tensor
    infoset: torch.Tensor


@dataclass
class _Front:
    """Unexpanded nodes: a state, and the choices some seats already made in this step."""

    state: State
    action: torch.Tensor  # [M, P, 1]
    pending: torch.Tensor  # [M, P], seats that still have to choose
    nature: torch.Tensor  # [M], nature moves here
    over: torch.Tensor  # [M]

    def __getitem__(self, rows: torch.Tensor) -> "_Front":
        return _Front(*(part[rows] for part in vars(self).values()))


class GameTree:
    """Every line of play of a small game, for exact calculations.

    Seats that move at the same time are written one after the other; the later
    ones do not see the earlier choices, because an information set is what
    ``observe`` shows, and that does not change until the step is played.

    All results are in terms of a strategy table: probabilities of shape
    ``[I, size]``, one row per information set.

    Args:
        simulator: A game with a single choice per decision (one head).

    Attributes:
        observation: What is seen in each information set, shape ``[I, observation_size]``.
        legal: Shape ``[I, size]``.
        owner: Whose information set it is, shape ``[I]``.
        keys: Fingerprints of the observations, sorted, shape ``[I]``.
    """

    def __init__(self, simulator: BaseTreeSimulator) -> None:
        self.simulator, self.space = simulator, simulator.action_space
        self.players = simulator.num_players
        self.layers: list[Layer] = []
        seen: list[tuple[torch.Tensor, ...]] = []  # observation, legal, owner of deciding nodes
        front = self._arrive(simulator.root(1, "cpu"))
        edge = (
            torch.zeros(1, dtype=torch.long),
            torch.full((1,), -1),
            torch.ones(1, dtype=torch.float64),
            torch.zeros(1, self.players, dtype=torch.float64),
        )
        while len(front.over):
            player = torch.where(front.pending.any(-1), front.pending.long().argmax(-1), -1)
            node = (player >= 0).nonzero()[:, 0]
            who = player[node]
            seen.append((
                simulator.observe(front.state)[node, who].float(),
                simulator.legal(front.state)[node, who],
                who,
            ))
            self.layers.append(Layer(*edge, player, torch.full_like(player, -1)))
            front, edge = self._expand(front, player)
        self._number(seen)

    def _arrive(self, state: State) -> _Front:
        """Describes states that a step has just led to."""
        over = self.simulator.done(state)
        nature = (self.simulator.chance(state).sum(-1) > 0) & ~over
        pending = self.simulator.active(state) & ~(over | nature)[:, None]
        action = torch.zeros(len(state), self.players, 1, dtype=torch.long)
        return _Front(state, action, pending, nature, over)

    def _expand(
        self, front: _Front, player: torch.Tensor
    ) -> tuple[_Front, tuple[torch.Tensor, ...]]:
        """Makes the next layer: nature's moves, choices that complete a step, and the others."""
        game = self.simulator
        fronts, edges = [], []

        def grow(
            new: _Front,
            parent: torch.Tensor,
            action: torch.Tensor,
            chance: torch.Tensor,
            reward: torch.Tensor,
        ) -> None:
            fronts.append(new)
            edges.append((parent, action, chance.double(), reward.double()))

        rows = front.nature.nonzero()[:, 0]
        if len(rows):
            chances = game.chance(front.state[rows]).double()
            chances /= chances.sum(-1, keepdim=True)  # exact, whatever precision the game uses
            which, outcome = chances.nonzero(as_tuple=True)
            state = game.apply_chance(front.state[rows[which]], outcome)
            none, zero = torch.full_like(which, -1), torch.zeros(len(which), self.players)
            grow(self._arrive(state), rows[which], none, chances[which, outcome], zero)

        rows = (~front.nature & ~front.over).nonzero()[:, 0]
        if len(rows):
            who = player[rows]
            legal = game.legal(front.state[rows])[torch.arange(len(rows)), who.clamp(min=0)]
            only = torch.zeros_like(legal)
            only[:, 0] = True  # a step in which nobody decides has one continuation
            which, option = torch.where(who[:, None] >= 0, legal, only).nonzero(as_tuple=True)
            next_ = front[rows[which]]
            who, child = who[which], torch.arange(len(which))
            deciding = who >= 0
            next_.action[child[deciding], who[deciding], 0] = option[deciding]
            next_.pending[child[deciding], who[deciding]] = False
            option = torch.where(deciding, option, -1)
            for complete in (True, False):
                part = (next_.pending.any(-1) != complete).nonzero()[:, 0]
                if not len(part):
                    continue
                new, reward = next_[part], torch.zeros(len(part), self.players)
                if complete:
                    state, reward = game.apply(new.state, new.action)
                    new = self._arrive(state)
                grow(new, rows[which[part]], option[part], torch.ones(len(part)), reward)

        if not fronts:
            empty = front[torch.zeros(0, dtype=torch.long)]
            return empty, ()
        columns = zip(*(vars(new).values() for new in fronts), strict=True)
        joined = [State.cat(c) if isinstance(c[0], State) else torch.cat(c) for c in columns]
        return _Front(*joined), tuple(torch.cat(parts) for parts in zip(*edges, strict=True))

    def _number(self, seen: list[tuple[torch.Tensor, ...]]) -> None:
        """Gives information sets their numbers and checks that they make sense."""
        observation, legal, owner = (torch.cat(parts) for parts in zip(*seen, strict=True))
        depth = torch.cat([torch.full((len(s[2]),), d) for d, s in enumerate(seen)])
        self.keys, number = fingerprint(observation).unique(return_inverse=True)
        first = torch.zeros_like(self.keys).scatter_reduce(
            0, number, torch.arange(len(number)), "amin", include_self=False
        )
        self.observation, self.legal, self.owner = observation[first], legal[first], owner[first]
        if not torch.equal(self.owner[number], owner):
            raise ValueError("two seats share an observation; let the observation say the seat")
        if not torch.equal(depth[first][number], depth):
            raise ValueError("the same observation occurs at different depths: moves are forgotten")
        start = 0
        for layer in self.layers:
            nodes = layer.player >= 0
            layer.infoset[nodes] = number[start : start + int(nodes.sum())]
            start += int(nodes.sum())

    # ---------- strategies ----------

    def uniform(self) -> torch.Tensor:
        """The strategy table that prefers nothing."""
        return self.space.uniform(self.legal).double()

    def agent(self, strategy: torch.Tensor) -> TabularAgent:
        """An agent that plays a strategy table in every seat."""
        return TabularAgent(self.keys, strategy.float())

    def strategy(self, agents: Sequence[BaseAgent]) -> torch.Tensor:
        """Writes agents as one strategy table.

        A mixture of agents becomes the single strategy that plays exactly like it: in an
        information set each member counts as much as it is likely to get there (and by its
        share alone where none of them ever gets).

        Args:
            agents: The agent of every seat.
        """
        table = self.uniform()
        for seat, agent in enumerate(agents):
            mine = self.owner == seat
            mixed, plain = torch.zeros_like(table), torch.zeros_like(table)
            weight = torch.zeros(len(table), dtype=torch.float64)
            for share, part in agent.components():
                own = torch.zeros_like(table)
                memory = part.begin(Draw(self.keys[mine]))
                chosen, _ = part.policy(self.observation[mine], self.legal[mine], memory)
                own[mine] = chosen.double()
                reach = share * self.own_reach(own)
                mixed += reach[:, None] * own
                plain += share * own
                weight += reach
            # Where the seat never gets by itself, what it would do there still matters: the
            # regrets on the way are measured against it.
            reached = (weight > 0)[:, None]
            strategy = torch.where(reached, mixed / weight.clamp(min=1e-300)[:, None], plain)
            table[mine] = strategy[mine]
        return table

    # ---------- exact calculations ----------

    def _reach(self, strategies: torch.Tensor) -> list[torch.Tensor]:
        """How likely every seat and nature are to play to each node.

        Args:
            strategies: ``T`` strategy tables, shape ``[T, I, size]``.

        Returns:
            Per layer, shape ``[T, M, P + 1]``; nature is the last column.
        """
        reach = [torch.ones(len(strategies), 1, self.players + 1, dtype=torch.float64)]
        for above, layer in zip(self.layers, self.layers[1:], strict=False):
            here = reach[-1][:, layer.parent]
            here[..., -1] *= layer.chance
            chosen = (layer.action >= 0).nonzero()[:, 0]
            parent = layer.parent[chosen]
            step = strategies[:, above.infoset[parent], layer.action[chosen]]
            here[:, chosen, above.player[parent]] *= step
            reach.append(here)
        return reach

    def own_reach(self, strategy: torch.Tensor) -> torch.Tensor:
        """How likely the owner of each information set is to play towards it, shape ``[I]``."""
        result = torch.zeros(len(self.keys), dtype=torch.float64)
        for layer, reach in zip(self.layers, self._reach(strategy[None]), strict=True):
            nodes = (layer.player >= 0).nonzero()[:, 0]
            result[layer.infoset[nodes]] = reach[0, nodes, layer.player[nodes]]
        return result

    def _backward(
        self, strategies: torch.Tensor, shares: torch.Tensor, respond: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Values from the leaves up.

        Args:
            strategies: ``T`` strategy tables, one of which all seats play together; shape
                ``[T, I, size]``.
            shares: How often each table is played, shape ``[T]``.
            respond: Seat that plays its best response instead. It does not know which table
                the others play.

        Returns:
            The value of the game to every seat ``[P]``, and for every information set and
            option the counterfactual value ``[I, size]``: summed over the nodes of the set,
            each weighted by how likely nature and the others are to play there.
        """
        reach, rounds = self._reach(strategies), len(strategies)
        options = torch.zeros_like(strategies[0])
        last = len(self.layers[-1].parent)
        value = torch.zeros(rounds, last, self.players, dtype=torch.float64)
        for depth in range(len(self.layers) - 1, 0, -1):
            layer, above = self.layers[depth], self.layers[depth - 1]
            total = value + layer.reward  # [T, M, P]
            chosen = (layer.action >= 0).nonzero()[:, 0]
            parent, action = layer.parent[chosen], layer.action[chosen]
            infoset, player = above.infoset[parent], above.player[parent]
            others = reach[depth - 1][:, parent]
            others[:, torch.arange(len(parent)), player] = 1.0
            worth = others.prod(-1) * total[:, chosen, player]  # [T, K]
            options.index_put_((infoset, action), shares @ worth, accumulate=True)
            play = strategies
            if respond is not None:
                best = self.space.greedy(options, self.legal)
                play = torch.where((self.owner == respond)[:, None], best, strategies)
            chance = layer.chance.repeat(rounds, 1)
            chance[:, chosen] *= play[:, infoset, action]
            value = torch.zeros(rounds, len(above.parent), self.players, dtype=torch.float64)
            value.index_add_(1, layer.parent, chance[..., None] * total)
        return shares @ value[:, 0], options

    def _alone(
        self, strategy: torch.Tensor, respond: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``_backward`` for a single strategy table."""
        return self._backward(strategy[None], torch.ones(1, dtype=torch.float64), respond)

    def values(self, strategy: torch.Tensor) -> torch.Tensor:
        """What the game is worth to every seat, shape ``[P]``."""
        return self._alone(strategy)[0]

    def regrets(self, strategy: torch.Tensor) -> torch.Tensor:
        """Counterfactual regret of not having played each option, shape ``[I, size]``."""
        options = self._alone(strategy)[1]
        return (options - (options * strategy).sum(-1, keepdim=True)) * self.legal

    def best_response(self, strategy: torch.Tensor, seat: int) -> float:
        """What ``seat`` can get at most while the others play ``strategy``."""
        return float(self._alone(strategy, respond=seat)[0][seat])

    def nash_conv(self, strategy: torch.Tensor) -> float:
        """Sum over the seats of what each could gain by changing alone; 0 in an equilibrium."""
        values = self.values(strategy)
        return sum(
            self.best_response(strategy, seat) - float(values[seat])
            for seat in range(self.players)
        )

    def cce_gaps(self, strategies: Sequence[torch.Tensor], weights: Sequence[float]) -> list[float]:
        """What each seat could gain by leaving a common plan before it knows the plan's draw.

        One of the strategy tables is drawn and all seats play it. If nobody gains by
        committing to a strategy of its own instead, that is a coarse correlated equilibrium,
        which is what the rounds of CFR converge to with any number of players.

        Args:
            strategies: Strategy tables, e.g. one per round.
            weights: How often each is drawn; need not add up to 1.
        """
        shares = torch.tensor(weights, dtype=torch.float64)
        shares, tables = shares / shares.sum(), torch.stack(list(strategies))
        values = self._backward(tables, shares)[0]
        return [
            float(self._backward(tables, shares, respond=seat)[0][seat] - values[seat])
            for seat in range(self.players)
        ]
