"""PPO with a critic that sees the whole game."""

import torch

from game_lib.core.arena import Arena
from game_lib.core.base_simulator import BaseSimulator
from game_lib.core.state import State
from game_lib.marl.method.ppo import PPO


class MAPPO(PPO):
    """Central critic, separate policies (Yu et al. 2022).

    The critic is only used in training, so it may see hidden information
    (``simulator.privileged``); the policy still sees only its seat's
    observation. ``critic_fn`` needs ``MAPPO.critic_size(simulator)`` inputs.
    """

    @staticmethod
    def critic_size(simulator: BaseSimulator) -> int:
        """Inputs of the critic for a game."""
        return simulator.privileged(simulator.reset(1, 0)).shape[1] + simulator.num_players

    def critic_input(
        self, arena: Arena, state: State, observation: torch.Tensor, seat: int
    ) -> torch.Tensor:
        """Everything there is to see, and whose future is asked for."""
        whose = torch.zeros(len(state), arena.simulator.num_players, device=state.device)
        whose[:, seat] = 1
        return torch.cat([arena.simulator.privileged(state), whose], -1)
