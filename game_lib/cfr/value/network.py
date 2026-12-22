"""Values of histories from a network."""

from collections.abc import Callable

import torch

from game_lib.cfr.fitting import Fitting, create, explained, regression
from game_lib.cfr.value.base import BaseValue
from game_lib.core.base_method import Batch, Metrics
from game_lib.core.base_model import BaseModel
from game_lib.core.random import derive
from game_lib.storage.append import AppendStorage


class NetworkValue(BaseValue):
    """One network per seat, fitted to the games of the newest round.

    Args:
        model_fn: Makes a network of ``NetworkValue.sizes(simulator)``.
        fresh: Whether to start from new weights every round instead of the last ones.
        **fitting: Settings of ``Fitting``: ``steps``, ``batch_size``, ``optimizer_fn``,
            ``device``.
    """

    def __init__(
        self, model_fn: Callable[[], BaseModel], fresh: bool = False, **fitting: object
    ) -> None:
        self.model_fn, self.fresh, self.fitting = model_fn, fresh, Fitting(**fitting)
        self.models: dict[int, BaseModel] = {}

    @torch.no_grad()
    def options(self, history: torch.Tensor, seat: int, outputs: int) -> torch.Tensor:
        """See ``BaseValue``."""
        if seat not in self.models:
            return torch.zeros(len(history), outputs, device=history.device)
        values = self.models[seat](history.to(self.fitting.device, torch.float32))
        return values.to(history.device)

    def learn(self, batch: Batch, seat: int, seed: int) -> Metrics:
        """See ``BaseValue``."""
        generator = torch.Generator().manual_seed(derive(seed, 1))
        storage = AppendStorage(self.fitting.device)
        storage.add(batch, generator)
        typical = storage.sample(min(len(storage), 65536), generator)
        notes = {}
        if seat in self.models:  # measured before learning: these games are new to the network
            notes["value_foresight"] = explained(self.models[seat], typical)
        if self.fresh or seat not in self.models:
            self.models[seat] = create(self.model_fn, derive(seed, 2), self.fitting.device)
            self.models[seat].prepare(typical["inputs"], typical["target"], typical["counts"])
        notes["value_loss"] = self.fitting(self.models[seat], storage, regression, generator)
        return notes

    def state_dict(self) -> dict:
        """The networks."""
        return {seat: model.state_dict() for seat, model in self.models.items()}

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.models = {seat: create(self.model_fn, 0, self.fitting.device) for seat in state}
        for seat, model in self.models.items():
            model.load_state_dict(state[seat])
