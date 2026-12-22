"""Random numbers that are pure functions of the game they belong to.

Every number depends only on (seed, clock, stream, position), never on a global
generator. Copying a game therefore copies its future, two copies that take
different actions meet the same luck, and the result of a game does not depend
on which other games are in the batch. ``native/game.hpp`` produces the same
numbers in C++.
"""

import torch

# Streams: nature, players, private memory (one per seat, 16 apart), sampling, shared memory.
GAME, ACTION, MEMORY, EXPLORE, TOGETHER = 1, 2, 3, 4, 5

_MASK = (1 << 64) - 1
_GOLDEN, _FIRST, _SECOND = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB


def _signed(value: int) -> int:
    """Reinterprets 64 bits as the signed integer that torch stores."""
    value &= _MASK
    return value - (1 << 64) if value >> 63 else value


def _shift(value: torch.Tensor, bits: int) -> torch.Tensor:
    """Logical right shift (torch shifts the sign bit in)."""
    return (value >> bits) & ((1 << (64 - bits)) - 1)


def mix(value: torch.Tensor) -> torch.Tensor:
    """Scrambles 64-bit integers (splitmix64).

    Args:
        value: Integers of any shape, dtype int64.

    Returns:
        Scrambled integers of the same shape.
    """
    value = value + _signed(_GOLDEN)
    value = (value ^ _shift(value, 30)) * _signed(_FIRST)
    value = (value ^ _shift(value, 27)) * _signed(_SECOND)
    return value ^ _shift(value, 31)


def derive(seed: int, *parts: int) -> int:
    """Makes a new seed for a named purpose, e.g. ``derive(seed, round, role)``.

    Args:
        seed: Seed to start from.
        *parts: Integers that name the purpose.

    Returns:
        A seed that is unrelated to those of other purposes.
    """
    value = torch.tensor([_signed(seed)])
    for part in parts:
        value = mix(value + part)
    return int(mix(value))


class Draw:
    """The random numbers of one moment: ``draw(3)`` gives three new numbers per game.

    Args:
        key: One 64-bit key per game, shape ``[N]``.
    """

    def __init__(self, key: torch.Tensor) -> None:
        self.key = key
        self.used = 0

    def __call__(self, count: int = 1) -> torch.Tensor:
        """Draws numbers that were not drawn before.

        Args:
            count: Numbers per game.

        Returns:
            Uniform numbers in ``[0, 1)``, shape ``[N, count]``, dtype float32.
        """
        position = torch.arange(self.used, self.used + count, device=self.key.device)
        self.used += count
        bits = mix(self.key[:, None] + position * _signed(_GOLDEN))  # [N, count]
        return _shift(bits, 40).float() * 2.0**-24


def stream(seed: torch.Tensor, clock: torch.Tensor, name: int) -> Draw:
    """Opens the random numbers of one purpose at one moment of every game.

    Args:
        seed: Seed of every game, shape ``[N]``.
        clock: Number of steps every game has taken, shape ``[N]``.
        name: Purpose, e.g. ``GAME`` or ``ACTION``.

    Returns:
        The numbers of that purpose.
    """
    return Draw(mix(mix(seed + clock * _signed(_FIRST)) + name))


def pick(chances: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
    """Draws one option per row by inverting the cumulative chances.

    Options with chance 0 are never drawn, also when rounding errors add up.

    Args:
        chances: Non-negative weights, shape ``[..., K]``; they need not add up to 1.
        numbers: One uniform number per row, shape ``[...]``.

    Returns:
        Positions of the drawn options, shape ``[...]``.
    """
    total = chances.cumsum(-1)
    end = total[..., -1]
    below_end = torch.nextafter(end, torch.zeros_like(end))
    point = torch.minimum(numbers * end, below_end)
    return (total <= point[..., None]).sum(-1).clamp(max=chances.shape[-1] - 1)
