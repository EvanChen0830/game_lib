"""Games that show a player's average strategy."""

from collections.abc import Sequence

import torch

from game_lib.agent.rule import UniformAgent
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import Batch
from game_lib.core.random import derive


def own_play(
    arena: Arena, agents: Sequence[BaseAgent], seats: Sequence[int], games: int, seed: int
) -> Batch:
    """Lets every seat in turn play its policy while all others play at random.

    The average strategy weights a round's policy by how likely the player
    itself was to get to a situation. In these games it gets there that often,
    times a factor that is the same in every round because the others always
    play alike. So the plain mean of all rows is the average strategy, with any
    number of players.

    Args:
        arena: The game.
        agents: The agent of every seat.
        seats: Whose average is wanted.
        games: Games per seat.
        seed: Seed of the batch.

    Returns:
        ``observation, legal, policy``, one row per decision of one of the seats.
    """
    rows = []
    others = UniformAgent(arena.simulator.action_space)
    for seat in seats:
        table: list[BaseAgent] = [others] * len(agents)
        table[seat] = agents[seat]
        start = arena.deal(table, games, derive(seed, seat))
        for turn in arena.run(start, table, consume=True):
            mine = turn.decision.active[:, seat]
            rows.append({
                "observation": turn.decision.observation[mine, seat],
                "legal": turn.decision.legal[mine, seat],
                "policy": turn.decision.policy[mine, seat],
            })
    return {name: torch.cat([row[name] for row in rows]) for name in rows[0]}
