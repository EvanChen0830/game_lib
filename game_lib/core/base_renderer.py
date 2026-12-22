"""The interface of a way to look at a game."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from game_lib.core.arena import Arena, Decision
from game_lib.core.base_agent import BaseAgent
from game_lib.core.state import State


@dataclass
class Frame:
    """One moment of a recorded game.

    Attributes:
        state: The game, one row.
        decision: What the seats saw and chose here; ``None`` in the last frame.
        reward: Utility every seat received on the way here, shape ``[P]``.
        total: Utility so far, shape ``[P]``.
    """

    state: State
    decision: Decision | None
    reward: torch.Tensor
    total: torch.Tensor


class BaseRenderer(ABC):
    """Shows recorded games.

    What one moment looks like belongs to the game, how moments are shown (as
    text, as a page) belongs to the renderer.

    Args:
        draw: Turns a frame into text or markup.
    """

    def __init__(self, draw: Callable[[Frame], str]) -> None:
        self.draw = draw

    @abstractmethod
    def show(self, frames: Sequence[Frame]) -> str:
        """Renders a recorded game and returns the result."""


def record(
    arena: Arena, agents: Sequence[BaseAgent], seed: int, max_steps: int | None = None
) -> list[Frame]:
    """Plays one game and keeps every moment.

    Args:
        arena: The game.
        agents: The agent of every seat.
        seed: Seed of the game.
        max_steps: Longest recording.

    Returns:
        The moments, first to last.
    """
    reward = total = torch.zeros(arena.simulator.num_players, device=arena.device)
    frames, table = [], arena.deal(agents, 1, seed)
    for turn in arena.run(table, agents, max_steps):
        frames.append(Frame(turn.before.state, turn.decision, reward, total))
        reward, table = turn.reward[0], turn.after
        total = total + reward
    return [*frames, Frame(table.state, None, reward, total)]
