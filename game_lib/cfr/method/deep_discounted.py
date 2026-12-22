"""Networks for the variants of CFR that forget negative regrets."""

import copy
from collections.abc import Callable

import torch

from game_lib.cfr.estimator.base import BaseEstimator
from game_lib.cfr.fitting import create
from game_lib.cfr.formulas import kept
from game_lib.cfr.method.deep import DeepCFR
from game_lib.core.base_method import Batch, Metrics
from game_lib.core.base_model import BaseModel
from game_lib.core.random import derive
from game_lib.core.space import Discrete


class _Preview(BaseModel):
    """The totals so far, and optionally the last regrets once more.

    Args:
        total: Has learned totals divided by the round.
        latest: Has learned the last round's regrets, or ``None``.
        factor: What the positive totals are multiplied by before the last regrets are added.
    """

    def __init__(self, total: BaseModel, latest: BaseModel | None, factor: float = 0.0) -> None:
        super().__init__(total.inputs, total.outputs)
        self.total, self.latest = total, latest
        self.register_buffer("factor", torch.tensor(factor))

    def body(self, inputs: torch.Tensor) -> torch.Tensor:
        """Regrets to be matched."""
        total = self.total(inputs).clamp(min=0)
        return total if self.latest is None else total * self.factor + self.latest(inputs)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Like ``body``: the two networks have scales of their own."""
        return self.body(observation)


class DeepDiscountedCFRPlus(DeepCFR):
    """DCFR+ and PDCFR+ with networks (Xu et al. 2025).

    Forgetting negative totals cannot be done by weighting samples, so the
    totals themselves are learned: each round's targets are the last network's
    positive answers, discounted, plus the new regrets. Only the newest samples
    are stored. The authors measure regrets with
    ``OutcomeSampling(.6, NetworkValue(...))``.

    The network learns totals divided by the round, which plays the same and
    keeps its answers in the size of one round's regrets.

    Args:
        space: The game's action space.
        model_fn: As for ``DeepCFR``.
        estimator: As for ``DeepCFR``. Its weights are not used: within a round they are equal
            for all samples of an information set.
        predictive: Expect the last regrets to come once more (PDCFR+), which takes a second
            network.
        alpha: Totals are multiplied by ``t^alpha / (t^alpha + 1)``. Default: the authors' 2.0,
            or 2.3 if ``predictive``.
        gamma: Policies are weighted by ``t^gamma`` in the average.
        **settings: As for ``DeepCFR``, except ``weight``.
    """

    def __init__(
        self,
        space: Discrete,
        model_fn: Callable[[], BaseModel],
        estimator: BaseEstimator,
        predictive: bool = False,
        alpha: float | None = None,
        gamma: float = 2.0,
        **settings: object,
    ) -> None:
        super().__init__(space, model_fn, estimator, weight=lambda t: t**gamma, **settings)
        self.predictive = predictive
        self.alpha = alpha or (2.3 if predictive else 2.0)

    def update(self, batch: Batch, seed: int) -> Metrics:
        """Learns the new totals from the old ones and the new regrets."""
        self.round, self.seed = self.round + 1, seed
        t, generator = self.round, torch.Generator().manual_seed(derive(seed, 1))
        regret = self.label(batch["regret"])
        total, before = regret, self.versions[-1].total if self.versions else None
        if before is not None:
            old = before(batch["observation"].to(self.device).float()).to(regret.device)
            total = (old.clamp(min=0) * (t - 1) * kept(t - 1, self.alpha) + regret) / t
        self.storage.clear()
        rows = {"observation": batch["observation"], "legal": batch["legal"]}
        weight = torch.ones(len(regret), device=regret.device)
        self.storage.add({**rows, "regret": regret, "total": total, "weight": weight}, generator)
        self._remember_play(batch, generator)

        model = before and copy.deepcopy(before).requires_grad_(True)
        model = model or create(self.model_fn, derive(seed, 2), self.device)
        metrics = self.regress(model, "total", generator, prepare=before is None)
        latest = None
        if self.predictive:
            latest = create(self.model_fn, derive(seed, 5), self.device)
            notes = self.regress(latest, "regret", generator)
            metrics |= {f"latest_{name}": value for name, value in notes.items()}
        version = _Preview(model, latest, t * kept(t, self.alpha)).to(self.device)
        self.versions.append(version.eval().requires_grad_(False))
        return {"samples": len(self.storage), **metrics}

    def blank(self) -> BaseModel:
        """See ``DeepCFR``."""
        latest = super().blank() if self.predictive else None
        return _Preview(super().blank(), latest).to(self.device)
