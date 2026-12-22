"""Agents that are one of several others, and agents that sometimes play at random."""

from collections.abc import Sequence

import torch

from game_lib.core.base_agent import BaseAgent
from game_lib.core.random import Draw, mix, pick
from game_lib.core.space import Discrete
from game_lib.core.state import State


class MixtureAgent(BaseAgent):
    """Draws one member when a game starts and plays it to the end.

    Drawing once per game, not once per decision, is what makes the mixture of
    all versions of a CFR learner equal to its average strategy. It also serves
    as a league: ``MixtureAgent([newest, older, rule], [2, 1, 1])``.

    Args:
        members: Agents to draw from; they may be mixtures themselves.
        weights: How often each is drawn; need not add up to 1.
        together: Whether mixtures in different seats draw the same number, and so the same
            member if their weights are equal.
    """

    def __init__(
        self, members: Sequence[BaseAgent], weights: Sequence[float], together: bool = False
    ) -> None:
        self.members, self.together = list(members), together
        self.weights = torch.tensor(weights, dtype=torch.float64)

    def begin(self, draw: Draw) -> State:
        """Draws who plays, and starts the memory of every member."""
        chances = self.weights.to(draw.key.device).expand(len(draw.key), -1)
        member = pick(chances, draw(1)[:, 0])
        starts = [
            other.begin(Draw(mix(draw.key + number + 1)))
            for number, other in enumerate(self.members)
        ]
        return State(member=member, **{f"m{i}": start for i, start in enumerate(starts)})

    def policy(
        self, observation: torch.Tensor, legal: torch.Tensor, memory: State
    ) -> tuple[torch.Tensor, State]:
        """Asks each member about the games it was drawn for."""
        chosen = torch.zeros(legal.shape, device=legal.device)
        for number in memory.member.unique().tolist():
            rows = (memory.member == number).nonzero()[:, 0]
            name = f"m{number}"
            kept = memory.fields[name]
            part, after = self.members[number].policy(observation[rows], legal[rows], kept[rows])
            chosen[rows] = part.to(chosen.dtype)
            memory = memory.replace(**{name: kept.put(rows, after)})
        return chosen, memory

    def components(self) -> list[tuple[float, BaseAgent]]:
        """The members' members, with the product of the weights."""
        shares = (self.weights / self.weights.sum()).tolist()
        return [
            (share * inner, agent)
            for share, member in zip(shares, self.members, strict=True)
            for inner, agent in member.components()
        ]


class ExploringAgent(BaseAgent):
    """Another agent that takes a random legal option now and then.

    Args:
        agent: Who usually decides.
        space: The game's action space.
        share: How often every head is drawn evenly instead.
    """

    def __init__(self, agent: BaseAgent, space: Discrete, share: float) -> None:
        self.agent, self.space, self.share = agent, space, share
        self.together = agent.together

    def begin(self, draw: Draw) -> State:
        """Starts the memory of the inner agent."""
        return self.agent.begin(draw)

    def policy(
        self, observation: torch.Tensor, legal: torch.Tensor, memory: State
    ) -> tuple[torch.Tensor, State]:
        """Mixes the inner policy with an even one."""
        policy, memory = self.agent.policy(observation, legal, memory)
        return (1 - self.share) * policy + self.share * self.space.uniform(legal), memory
