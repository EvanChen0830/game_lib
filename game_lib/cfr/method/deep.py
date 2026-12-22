"""Counterfactual regret minimisation with networks."""

import copy
from collections.abc import Callable, Sequence

import torch

from game_lib.agent.mixture import MixtureAgent
from game_lib.agent.network import NetworkAgent
from game_lib.agent.rule import UniformAgent
from game_lib.cfr.estimator.base import BaseEstimator
from game_lib.cfr.matching import regret_matching
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import BaseMethod, Batch, Metrics
from game_lib.core.base_model import BaseModel
from game_lib.core.base_storage import BaseStorage
from game_lib.core.random import derive
from game_lib.core.space import Discrete
from game_lib.storage.append import AppendStorage


class DeepCFR(BaseMethod):
    """One network fitted to the regrets of all rounds (Brown et al. 2019).

    Every round: measure regrets with the newest policy, add them to the
    storage, fit a new network to everything in it. The new policy is regret
    matching on that network. The result is the average policy: every version is
    kept, and one is drawn per game, later ones more often.

    Args:
        space: The game's action space.
        model_fn: Makes a new network with ``space.size`` outputs.
        estimator: How regrets are measured.
        games: Games per round, shared evenly by the seats this method plays.
        steps: Optimiser steps per fit.
        batch_size: Samples per step.
        weight: ``round -> weight`` of that round's samples and of its policy in the average.
        optimizer_fn: ``parameters -> optimizer``.
        storage: Where samples are kept. Default: all of them, on ``device``.
        device: Where networks are fitted.
    """

    def __init__(
        self,
        space: Discrete,
        model_fn: Callable[[], BaseModel],
        estimator: BaseEstimator,
        games: int = 1024,
        steps: int = 500,
        batch_size: int = 1024,
        weight: Callable[[int], float] = lambda t: t,
        optimizer_fn: Callable[..., torch.optim.Optimizer] = lambda p: torch.optim.Adam(p, 2e-3),
        storage: BaseStorage | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.space, self.model_fn, self.estimator = space, model_fn, estimator
        self.games, self.steps, self.batch_size = games, steps, batch_size
        self.weight, self.optimizer_fn, self.device = weight, optimizer_fn, device
        self.storage = AppendStorage(device) if storage is None else storage
        self.round = 0
        self.versions: list[BaseModel] = []

    def head(self, version: int) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """How outputs of a version (counted from 1) become a policy: regret matching."""
        return lambda outputs, legal: regret_matching(self.space, outputs, legal, greedy=True)

    def collect(
        self, arena: Arena, agents: Sequence[BaseAgent], seats: Sequence[int], seed: int
    ) -> tuple[Batch, Metrics]:
        """Measures regrets in each of the seats."""
        parts, notes = [], []
        for seat in seats:
            batch, metrics = self.estimator.estimate(
                arena, agents, seat, self.games // len(seats), derive(seed, seat)
            )
            parts.append(batch)
            notes.append(metrics)
        batch = {name: torch.cat([part[name] for part in parts]) for name in parts[0]}
        return batch, {k: sum(note[k] for note in notes) / len(notes) for k in notes[0]}

    def update(self, batch: Batch, seed: int) -> Metrics:
        """Stores the samples and fits a new version to everything stored."""
        self.round += 1
        generator = torch.Generator().manual_seed(derive(seed, 1))
        weight = torch.full((len(batch["regret"]),), float(self.weight(self.round)))
        self.storage.add({**batch, "weight": weight}, generator)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(derive(seed, 2))
            model = self.model_fn().to(self.device)
        typical = self.storage.sample(min(len(self.storage), 65536), generator)
        model.prepare(typical["observation"], typical["regret"][typical["legal"]])
        heaviest = float(self.weight(self.round))
        loss = self._fit(model, heaviest, generator)
        self.versions.append(model.eval().requires_grad_(False))
        return {"samples": len(self.storage), "loss": loss}

    def _fit(self, model: BaseModel, heaviest: float, generator: torch.Generator) -> float:
        """Weighted least squares on legal options; returns the mean loss of the last tenth."""
        optimizer = self.optimizer_fn(model.parameters())
        losses = []
        for _ in range(self.steps):
            rows = self.storage.sample(self.batch_size, generator)
            rows = {name: column.to(self.device) for name, column in rows.items()}
            error = (model(rows["observation"].float()) - rows["regret"]) / model.scale
            error = error.square() * rows["legal"] * (rows["weight"][:, None] / heaviest)
            loss = error.sum() / rows["legal"].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        return float(torch.stack(losses[-max(1, self.steps // 10) :]).mean())

    def _agent(self, version: int) -> NetworkAgent:
        return NetworkAgent(self.versions[version - 1], self.head(version))

    def acting(self) -> BaseAgent:
        """The newest version; at first, no preference."""
        return self._agent(self.round) if self.versions else UniformAgent(self.space)

    def result(self) -> BaseAgent:
        """The average of all versions, each weighted like its samples."""
        if not self.versions:
            return self.acting()
        numbers = range(1, self.round + 1)
        return MixtureAgent([self._agent(t) for t in numbers], [self.weight(t) for t in numbers])

    def state_dict(self) -> dict:
        """All versions and all samples."""
        return {
            "round": self.round,
            "versions": [copy.deepcopy(model).cpu().state_dict() for model in self.versions],
            "storage": self.storage.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.round = state["round"]
        self.versions = []
        for weights in state["versions"]:
            model = self.model_fn().to(self.device)
            model.load_state_dict(weights)
            self.versions.append(model.eval().requires_grad_(False))
        self.storage.load_state_dict(state["storage"])
