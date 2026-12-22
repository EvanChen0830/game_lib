"""Counterfactual regret minimisation with networks."""

import copy
from collections.abc import Callable, Sequence

import torch

from game_lib.agent.mixture import MixtureAgent
from game_lib.agent.network import NetworkAgent
from game_lib.agent.rule import UniformAgent
from game_lib.cfr.average import own_play
from game_lib.cfr.estimator.base import BaseEstimator
from game_lib.cfr.fitting import Fitting, create, explained, regression
from game_lib.cfr.matching import regret_matching
from game_lib.core.arena import Arena
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_method import BaseMethod, Batch, Metrics
from game_lib.core.base_model import BaseModel
from game_lib.core.base_storage import BaseStorage
from game_lib.core.random import derive
from game_lib.core.space import Discrete
from game_lib.storage.append import AppendStorage

_TYPICAL = 65536  # rows that are enough to measure scales and the quality of a fit


class DeepCFR(BaseMethod):
    """One network fitted to the regrets of all rounds (Brown et al. 2019).

    Every round: measure regrets with the newest policy, add them to the
    storage, fit a new network to everything in it. The new policy is regret
    matching on that network. The result is the average policy. By default every
    version is kept and one is drawn per game, later ones more often (SD-CFR,
    Steinberger 2019), which adds no error of its own; with ``policy_fn`` a
    second network learns the average instead, as in the original paper.

    Args:
        space: The game's action space.
        model_fn: Makes a new network with ``space.size`` outputs.
        estimator: How regrets are measured.
        games: Games per round, shared evenly by the seats this method plays.
        steps: Optimiser steps per fit.
        batch_size: Samples per step.
        weight: ``round -> weight`` of that round's samples and of its policy in the average.
        label: ``regret -> regret``, applied before storing, e.g. ``lambda r: r.clamp(-9, 9)``.
        policy_fn: Makes the network for the average policy, ``space.size`` outputs.
        holdout: Share of the samples kept apart to see how well the fit carries over.
        optimizer_fn: ``parameters -> optimizer``.
        storage: Where samples are kept. Default: all of them, on ``device``.
        policy_storage: The same for the samples of ``policy_fn``.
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
        label: Callable[[torch.Tensor], torch.Tensor] = lambda regret: regret,
        policy_fn: Callable[[], BaseModel] | None = None,
        holdout: float = 0.0,
        optimizer_fn: Callable[..., torch.optim.Optimizer] = lambda p: torch.optim.Adam(p, 2e-3),
        storage: BaseStorage | None = None,
        policy_storage: BaseStorage | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.space, self.model_fn, self.estimator = space, model_fn, estimator
        self.games, self.weight, self.label = games, weight, label
        self.policy_fn, self.holdout, self.device = policy_fn, holdout, device
        self.fitting = Fitting(steps, batch_size, optimizer_fn, device)
        self.storage = AppendStorage(device) if storage is None else storage
        self.policy_storage = AppendStorage(device) if policy_storage is None else policy_storage
        self.held_out = AppendStorage(device)
        self.round, self.seed = 0, 0
        self.versions: list[BaseModel] = []
        self.average: tuple[int, BaseModel] | None = None  # round it was fitted in, network

    def head(self, version: int) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """How outputs of a version (counted from 1) become a policy: regret matching."""
        return lambda outputs, legal: regret_matching(self.space, outputs, legal, greedy=True)

    def collect(
        self, arena: Arena, agents: Sequence[BaseAgent], seats: Sequence[int], seed: int
    ) -> tuple[Batch, Metrics]:
        """Measures regrets in each of the seats, and plays for the policy network if wanted."""
        parts, notes, games = [], [], self.games // len(seats)
        for seat in seats:
            batch, metrics = self.estimator.estimate(
                arena, agents, seat, games, derive(seed, seat)
            )
            parts.append(batch)
            notes.append(metrics)
        batch = {name: torch.cat([part[name] for part in parts]) for name in parts[0]}
        if self.policy_fn is not None:
            played = own_play(arena, agents, seats, games, derive(seed, -1))
            batch |= {f"own_{name}": column for name, column in played.items()}
        return batch, {k: sum(note[k] for note in notes) / len(notes) for k in notes[0]}

    def update(self, batch: Batch, seed: int) -> Metrics:
        """Stores the samples and fits a new version to everything stored."""
        self.round, self.seed = self.round + 1, seed
        generator = torch.Generator().manual_seed(derive(seed, 1))
        rows = {
            "observation": batch["observation"],
            "legal": batch["legal"],
            "regret": self.label(batch["regret"]),
            "weight": batch["weight"] * self.weight(self.round),
        }
        if self.holdout:
            apart = torch.rand(len(rows["weight"]), generator=generator) < self.holdout
            apart = apart.to(rows["weight"].device)
            self.held_out.add({name: column[apart] for name, column in rows.items()}, generator)
            rows = {name: column[~apart] for name, column in rows.items()}
        self.storage.add(rows, generator)
        self._remember_play(batch, generator)
        model = create(self.model_fn, derive(seed, 2), self.device)
        metrics = self.regress(model, "regret", generator)
        self.versions.append(model.eval().requires_grad_(False))
        return {"samples": len(self.storage), **metrics}

    def _remember_play(self, batch: Batch, generator: torch.Generator) -> None:
        """Stores what the policy network learns from."""
        if self.policy_fn is None:
            return
        rows = {name: batch[f"own_{name}"] for name in ("observation", "legal", "policy")}
        weight = torch.full((len(rows["policy"]),), float(self.weight(self.round)))
        self.policy_storage.add({**rows, "weight": weight}, generator)

    def regress(
        self, model: BaseModel, column: str, generator: torch.Generator, prepare: bool = True
    ) -> Metrics:
        """Fits a network to a column of the storage.

        Args:
            model: Changed in place.
            column: Name of the targets.
            generator: Source of randomness.
            prepare: Whether to measure the scales of inputs and targets first.

        Returns:
            Loss, and the share of the targets' variance that the fit explains.
        """
        typical = self.storage.sample(min(len(self.storage), _TYPICAL), generator)
        unit = typical["weight"].mean()

        def task(rows: Batch) -> Batch:
            weight = rows["weight"] / unit.to(rows["weight"].device)
            named = {"inputs": rows["observation"], "target": rows[column]}
            return {**named, "counts": rows["legal"], "weight": weight}

        def on_device(rows: Batch) -> Batch:
            return {name: values.to(self.device) for name, values in rows.items()}

        if prepare:
            groups = self.space.head_of
            model.prepare(typical["observation"], typical[column], typical["legal"], groups)
        learn = lambda network, rows: regression(network, task(rows))
        metrics = {"loss": self.fitting(model, self.storage, learn, generator)}
        metrics["explained"] = explained(model, task(on_device(typical)))
        if len(self.held_out):
            apart = self.held_out.sample(min(len(self.held_out), _TYPICAL), generator)
            metrics["explained_held_out"] = explained(model, task(on_device(apart)))
        return metrics

    def _agent(self, version: int) -> NetworkAgent:
        return NetworkAgent(self.versions[version - 1], self.head(version))

    def acting(self) -> BaseAgent:
        """The newest version; at first, no preference."""
        return self._agent(self.round) if self.versions else UniformAgent(self.space)

    def _mixture(self, together: bool) -> BaseAgent:
        if not self.versions:
            return self.acting()
        numbers = range(1, self.round + 1)
        members, weights = [self._agent(t) for t in numbers], [self.weight(t) for t in numbers]
        return MixtureAgent(members, weights, together)

    def rounds(self) -> BaseAgent:
        """All versions; every seat that is played by such a method draws the same one."""
        return self._mixture(together=True)

    def result(self) -> BaseAgent:
        """The average of all versions, each weighted like its samples."""
        if self.policy_fn is None or not self.versions:
            return self._mixture(together=False)
        if self.average is None or self.average[0] != self.round:
            self.average = (self.round, self._fit_average())
        return NetworkAgent(self.average[1], self.space.distribution)

    def _fit_average(self) -> BaseModel:
        """Fits the policy network: squared error of the probabilities, weighted by round."""
        generator = torch.Generator().manual_seed(derive(self.seed, 3))
        model = create(self.policy_fn, derive(self.seed, 4), self.device)
        storage, unit = self.policy_storage, self.weight(self.round)
        model.prepare(storage.sample(min(len(storage), _TYPICAL), generator)["observation"])

        def loss(network: BaseModel, rows: Batch) -> torch.Tensor:
            outputs = network(rows["observation"].float())
            error = self.space.distribution(outputs, rows["legal"]) - rows["policy"]
            return (error.square().sum(-1) * rows["weight"] / unit).mean()

        self.fitting(model, storage, loss, generator)
        return model.eval().requires_grad_(False)

    def blank(self) -> BaseModel:
        """A network into which a stored version can be loaded."""
        return create(self.model_fn, 0, self.device)

    def state_dict(self) -> dict:
        """All versions, all samples, and what the estimator learned."""
        return {
            "round": self.round,
            "seed": self.seed,
            "versions": [copy.deepcopy(model).cpu().state_dict() for model in self.versions],
            "storage": self.storage.state_dict(),
            "policy_storage": self.policy_storage.state_dict(),
            "held_out": self.held_out.state_dict(),
            "estimator": self.estimator.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.round, self.seed, self.versions = state["round"], state["seed"], []
        for weights in state["versions"]:
            model = self.blank()
            model.load_state_dict(weights)
            self.versions.append(model.eval().requires_grad_(False))
        for name in ("storage", "policy_storage", "held_out", "estimator"):
            getattr(self, name).load_state_dict(state[name])
