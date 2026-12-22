"""Proximal policy optimisation, every role for itself."""

from collections.abc import Callable, Sequence

import torch

from game_lib.agent.network import NetworkAgent
from game_lib.core.arena import Arena, Turn
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import BaseMethod, Batch, Metrics
from game_lib.core.base_model import BaseModel
from game_lib.core.random import derive
from game_lib.core.space import ActionSpace
from game_lib.core.state import State
from game_lib.storage.append import AppendStorage


class PPO(BaseMethod):
    """Independent PPO (Schulman et al. 2017): the other players are part of the world.

    Seats may decide at different times: what a seat earns between two of its
    decisions belongs to the first of them.

    Args:
        space: The game's action space.
        policy_fn: Makes the policy network, ``space.size`` outputs.
        critic_fn: Makes the critic, one output. Its inputs are what ``critic_input`` returns.
        games: Games per round.
        max_steps: Longest game; a longer one is cut and the critic values the rest.
        discount: Factor per decision.
        smoothing: Lambda of generalised advantage estimation.
        clip: Largest change of an action's probability per round.
        entropy: Weight of the entropy bonus.
        epochs: Passes over the data per round.
        batch_size: Decisions per optimiser step.
        optimizer_fn: ``parameters -> optimizer``.
        device: Where networks are trained.
        seed: Seed of the first weights.
    """

    def __init__(
        self,
        space: ActionSpace,
        policy_fn: Callable[[], BaseModel],
        critic_fn: Callable[[], BaseModel],
        games: int = 512,
        max_steps: int | None = None,
        discount: float = 0.99,
        smoothing: float = 0.95,
        clip: float = 0.2,
        entropy: float = 0.01,
        epochs: int = 4,
        batch_size: int = 2048,
        optimizer_fn: Callable[..., torch.optim.Optimizer] = lambda p: torch.optim.Adam(p, 1e-3),
        device: torch.device | str = "cpu",
        seed: int = 0,
    ) -> None:
        self.space, self.games, self.max_steps, self.device = space, games, max_steps, device
        self.discount, self.smoothing, self.clip = discount, smoothing, clip
        self.entropy, self.epochs, self.batch_size = entropy, epochs, batch_size
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(derive(seed))
            self.model, self.critic = policy_fn().to(device), critic_fn().to(device)
        parameters = [*self.model.parameters(), *self.critic.parameters()]
        self.optimizer = optimizer_fn(parameters)
        self.round = 0
        self.storage = AppendStorage(device)

    def critic_input(
        self, arena: Arena, state: State, observation: torch.Tensor, seat: int
    ) -> torch.Tensor:
        """What the critic sees; here only what the seat itself sees.

        Args:
            arena: The game.
            state: ``M`` games.
            observation: What ``seat`` sees in them, shape ``[M, observation_size]``.
            seat: Whose future is valued.
        """
        return observation

    @torch.no_grad()
    def _value(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.critic(inputs.to(self.device).float())[:, 0].to(inputs.device)

    def collect(
        self, arena: Arena, agents: Sequence[BaseAgent], seats: Sequence[int], seed: int
    ) -> tuple[Batch, Metrics]:
        """Plays games and computes advantages."""
        table = arena.deal(agents, self.games, seed)
        turns = list(arena.run(table, agents, self.max_steps))
        batches, earned = [], 0.0
        for seat in seats:
            batch, total = self._advantages(arena, turns, seat)
            batches.append(batch)
            earned += float(total) / len(seats)
        batch = {name: torch.cat([part[name] for part in batches]) for name in batches[0]}
        return batch, {"utility": earned}

    def _advantages(
        self, arena: Arena, turns: Sequence[Turn], seat: int
    ) -> tuple[Batch, torch.Tensor]:
        """Goes backwards through the games of one seat.

        Returns:
            One row per decision, and the mean utility per game.
        """
        zero = torch.zeros(self.games, device=arena.device)
        ahead, value_ahead, income, total = zero.clone(), zero.clone(), zero.clone(), zero.clone()
        rows = []
        for turn in reversed(turns):
            cut = (turn.ended & ~turn.done).nonzero()[:, 0]
            if len(cut):
                state = turn.after.state[cut]
                seen = arena.simulator.observe(state)[:, seat]
                value_ahead[turn.rows[cut]] = self._value(
                    self.critic_input(arena, state, seen, seat)
                )
            income[turn.rows] += turn.reward[:, seat]
            total[turn.rows] += turn.reward[:, seat]
            mine = turn.decision.active[:, seat].nonzero()[:, 0]
            if not len(mine):
                continue
            game, decision = turn.rows[mine], turn.decision
            seen = decision.observation[mine, seat]
            critic_input = self.critic_input(arena, turn.before.state[mine], seen, seat)
            value = self._value(critic_input)
            surprise = income[game] + self.discount * value_ahead[game] - value
            advantage = surprise + self.discount * self.smoothing * ahead[game]
            ahead[game], value_ahead[game], income[game] = advantage, value, 0.0
            policy, action = decision.policy[mine, seat], decision.action[mine, seat]
            rows.append({
                "observation": seen,
                "critic_input": critic_input,
                "legal": decision.legal[mine, seat],
                "action": action,
                "log_prob": self.space.log_prob(policy, action),
                "advantage": advantage,
                "target": advantage + value,
            })
        batch = {name: torch.cat([row[name] for row in rows]) for name in rows[0]}
        return batch, total.mean()

    def update(self, batch: Batch, seed: int) -> Metrics:
        """Improves policy and critic on the new data, then forgets it."""
        self.round += 1
        generator = torch.Generator().manual_seed(derive(seed, 1))
        if self.round == 1:
            self.model.prepare(batch["observation"].to(self.device))
            self.critic.prepare(batch["critic_input"].to(self.device), batch["target"])
        advantage = batch["advantage"]
        spread = advantage.std(correction=0).clamp(min=1e-6)
        self.storage.clear()
        self.storage.add({**batch, "advantage": (advantage - advantage.mean()) / spread}, generator)
        notes = [
            self._step(rows)
            for _ in range(self.epochs)
            for rows in self.storage.batches(self.batch_size, generator)
        ]
        self.storage.clear()
        means = torch.stack(notes).mean(0).tolist()
        return dict(zip(("policy_loss", "critic_loss", "entropy"), means, strict=True))

    def _step(self, rows: Batch) -> torch.Tensor:
        """One optimiser step."""
        outputs = self.model(rows["observation"].float())
        policy = self.space.distribution(outputs, rows["legal"])
        ratio = (self.space.log_prob(policy, rows["action"]) - rows["log_prob"]).exp()
        gain = ratio * rows["advantage"]
        capped = ratio.clamp(1 - self.clip, 1 + self.clip) * rows["advantage"]
        policy_loss = -torch.minimum(gain, capped).mean()
        error = self.critic(rows["critic_input"].float())[:, 0] - rows["target"]
        critic_loss = (error / self.critic.scale).square().mean()
        entropy = self.space.entropy(policy).mean()
        self.optimizer.zero_grad()
        (policy_loss + 0.5 * critic_loss - self.entropy * entropy).backward()
        for model in (self.model, self.critic):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        self.optimizer.step()
        return torch.stack([policy_loss, critic_loss, entropy]).detach()

    def acting(self) -> NetworkAgent:
        """The current policy."""
        return NetworkAgent(self.model, self.space.distribution)

    def state_dict(self) -> dict:
        """Networks and optimiser."""
        return {
            "round": self.round,
            "model": self.model.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.round = state["round"]
        self.model.load_state_dict(state["model"])
        self.critic.load_state_dict(state["critic"])
        self.optimizer.load_state_dict(state["optimizer"])
