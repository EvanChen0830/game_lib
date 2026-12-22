"""A shared resource that everybody can use up."""

import torch

from game_lib.core.base_simulator import BaseSimulator
from game_lib.core.random import Draw
from game_lib.core.space import Discrete
from game_lib.core.state import State


class Fishery(BaseSimulator):
    """Boats share one fish population, season after season.

    All choose an effort of 0 to 4 at the same time. Fish left in the water
    multiply, by a random factor, and fastest when the sea is half full. So the
    boats catch most together by holding back, while each alone catches more by
    not doing so.

    Args:
        boats: Number of players.
        seasons: Length of a game; it ends earlier when the fish are gone.
        capacity: Most fish the sea can feed.
    """

    def __init__(self, boats: int = 3, seasons: int = 15, capacity: float = 30.0) -> None:
        self.num_players, self.seasons, self.capacity = boats, seasons, capacity
        self.action_space = Discrete(5)
        self.observation_size = 2

    def initial(self, draw: Draw) -> State:
        """Starts with a half to a full sea."""
        fish = self.capacity * (0.5 + 0.5 * draw(1)[:, 0])
        return State(fish=fish, season=torch.zeros_like(fish))

    def transition(
        self, state: State, action: torch.Tensor, draw: Draw
    ) -> tuple[State, torch.Tensor]:
        """Shares the catch, then lets the rest multiply by luck."""
        effort = action[..., 0].float()  # [N, P]
        wanted = effort.sum(1).clamp(min=1e-6)
        catch = effort * (state.fish / wanted).clamp(max=1.0)[:, None]
        left = state.fish - catch.sum(1)
        growth = (0.4 + 0.4 * draw(1)[:, 0]) * left * (1 - left / self.capacity)
        return state.replace(fish=left + growth, season=state.season + 1), catch

    def observe(self, state: State) -> torch.Tensor:
        """Everybody sees the fish and the season."""
        seen = torch.stack([state.fish / self.capacity, state.season / self.seasons], -1)
        return seen[:, None].expand(-1, self.num_players, -1)

    def done(self, state: State) -> torch.Tensor:
        """Ends after the last season, or when the fish are gone."""
        return (state.season >= self.seasons) | (state.fish < 0.5)
