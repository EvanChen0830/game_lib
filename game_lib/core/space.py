"""What a player can choose, and how numbers become a choice.

A policy is described by a row of ``size`` numbers, an action by a row of
``dims`` numbers. The space converts between them, so agents and learning rules
never ask which kind of action a game has.
"""

from abc import ABC, abstractmethod

import torch

from game_lib.core.random import pick


class ActionSpace(ABC):
    """Interface of an action space.

    Attributes:
        size: Numbers that describe the policy of one decision.
        dims: Numbers in one action.
    """

    size: int
    dims: int

    @abstractmethod
    def distribution(self, outputs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Turns unrestricted network outputs into a policy.

        Args:
            outputs: Any numbers, shape ``[M, size]``.
            legal: Allowed options, shape ``[M, size]``.

        Returns:
            Policies, shape ``[M, size]``.
        """

    @abstractmethod
    def uniform(self, legal: torch.Tensor) -> torch.Tensor:
        """Returns the policy that prefers nothing, shape ``[M, size]``."""

    @abstractmethod
    def sample(self, policy: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
        """Draws actions.

        Args:
            policy: Policies, shape ``[..., size]``.
            numbers: Uniform random numbers, shape ``[..., dims]``.

        Returns:
            Actions, shape ``[..., dims]``.
        """

    @abstractmethod
    def log_prob(self, policy: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Log probability of actions ``[M, dims]`` under policies ``[M, size]``: ``[M]``."""

    @abstractmethod
    def entropy(self, policy: torch.Tensor) -> torch.Tensor:
        """Entropy of policies ``[M, size]``: ``[M]``."""


class Discrete(ActionSpace):
    """One or several choices among a fixed number of options, made at the same time.

    ``Discrete(5)`` is one choice among five. ``Discrete(move=5, signal=3)`` is two
    choices made together; a policy then has 8 numbers, and every choice (head) is
    normalised on its own.

    Args:
        options: Number of options of a single choice.
        **heads: Number of options of every named choice.
    """

    def __init__(self, options: int = 0, **heads: int) -> None:
        self.heads = heads or {"choice": options}
        self.sizes = list(self.heads.values())
        self.size, self.dims = sum(self.sizes), len(self.sizes)
        self.offsets = [sum(self.sizes[:head]) for head in range(self.dims)]
        self.head_of = [head for head, size in enumerate(self.sizes) for _ in range(size)]
        self.option_of = [option for size in self.sizes for option in range(size)]

    def split(self, values: torch.Tensor) -> list[torch.Tensor]:
        """Cuts a row of ``size`` numbers into one piece per head."""
        return list(values.split(self.sizes, -1))

    def per_head(self, values: torch.Tensor) -> torch.Tensor:
        """Sums a row of ``size`` numbers within every head and repeats the sum over the head."""
        parts = [part.sum(-1, keepdim=True).expand_as(part) for part in self.split(values)]
        return torch.cat(parts, -1)

    def flat(self, action: torch.Tensor) -> torch.Tensor:
        """Positions of the chosen options among the ``size`` numbers, shape ``[..., dims]``."""
        return action + torch.tensor(self.offsets, device=action.device)

    def distribution(self, outputs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Softmax over the legal options of every head."""
        outputs = outputs.masked_fill(~legal, -1e9)
        policy = torch.cat([part.softmax(-1) for part in self.split(outputs)], -1)
        return policy * legal

    def greedy(self, outputs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """The policy that always takes the largest legal output of every head."""
        best = [
            torch.nn.functional.one_hot(part.argmax(-1), part.shape[-1])
            for part in self.split(outputs.masked_fill(~legal, -torch.inf))
        ]
        return torch.cat(best, -1).to(outputs.dtype) * legal

    def alternatives(
        self, action: torch.Tensor, legal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lists every action that differs from the drawn one in at most one head.

        Args:
            action: Drawn actions, shape ``[M, dims]``.
            legal: Allowed options, shape ``[M, size]``.

        Returns:
            For each of the ``K`` alternatives: the row it belongs to ``[K]``, the option it
            tries among the ``size`` numbers ``[K]``, and the whole action ``[K, dims]``.
        """
        rows, options = legal.nonzero(as_tuple=True)
        heads = torch.tensor(self.head_of, device=action.device)[options]
        values = torch.tensor(self.option_of, device=action.device)[options]
        changed = action[rows].scatter(1, heads[:, None], values[:, None])
        return rows, options, changed

    def uniform(self, legal: torch.Tensor) -> torch.Tensor:
        """Every legal option of a head alike."""
        chances = legal.float()
        return chances / self.per_head(chances).clamp(min=1)

    def sample(self, policy: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
        """Inverts the cumulative probabilities of every head."""
        chosen = [
            pick(part, numbers[..., head]) for head, part in enumerate(self.split(policy))
        ]
        return torch.stack(chosen, -1)

    def log_prob(self, policy: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Sum over the heads of the log probability of the chosen option."""
        return policy.gather(-1, self.flat(action)).clamp(min=1e-12).log().sum(-1)

    def entropy(self, policy: torch.Tensor) -> torch.Tensor:
        """Sum of the heads' entropies."""
        return -(policy * policy.clamp(min=1e-12).log()).sum(-1)


class Box(ActionSpace):
    """Real numbers, drawn from a normal distribution per dimension.

    A policy row holds the means and then the logarithms of the standard
    deviations. The bounds only set the scale; a game cuts actions itself where
    its rules need it.

    Args:
        low: Usual smallest value.
        high: Usual largest value.
        dims: Numbers in one action.
    """

    def __init__(self, low: float, high: float, dims: int = 1) -> None:
        self.centre, self.half = (low + high) / 2, (high - low) / 2
        self.dims, self.size = dims, 2 * dims

    def distribution(self, outputs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Outputs of 0 mean the centre of the box with half its half-width as spread."""
        mean, spread = outputs.chunk(2, -1)
        spread = (spread - 0.7).clamp(-5, 1) + torch.tensor(self.half).log().item()
        return torch.cat([self.centre + self.half * mean, spread], -1)

    def uniform(self, legal: torch.Tensor) -> torch.Tensor:
        """A wide distribution around the centre."""
        return self.distribution(torch.zeros_like(legal, dtype=torch.float32), legal)

    def _normal(self, policy: torch.Tensor) -> torch.distributions.Normal:
        mean, spread = policy.chunk(2, -1)
        return torch.distributions.Normal(mean, spread.exp())

    def sample(self, policy: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
        """Inverts the cumulative normal distribution."""
        return self._normal(policy).icdf(numbers.clamp(1e-6, 1 - 1e-6))

    def log_prob(self, policy: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Sum over the dimensions of the log density."""
        return self._normal(policy).log_prob(action).sum(-1)

    def entropy(self, policy: torch.Tensor) -> torch.Tensor:
        """Sum of the dimensions' entropies."""
        return self._normal(policy).entropy().sum(-1)
