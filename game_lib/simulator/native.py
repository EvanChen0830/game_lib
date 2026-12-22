"""Games written in C++."""

import ctypes
import hashlib
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import torch

from game_lib.core.base_simulator import BaseSimulator
from game_lib.core.random import Draw
from game_lib.core.space import Discrete
from game_lib.core.state import State

HEADERS = Path(__file__).parents[1] / "native"
CACHE = Path.home() / ".cache" / "game_lib"


def compile_game(source: Path, include: Sequence[Path] = (), flags: Sequence[str] = ()) -> Path:
    """Compiles a game, unless exactly this code was compiled before.

    The library is named after a hash of the preprocessed source, so a change in
    any included header gives a new library and never disturbs a running job.

    Args:
        source: C++ file that ends with ``GAME_LIB_EXPORT(Game)``.
        include: More folders with headers.
        flags: More compiler flags.

    Returns:
        Path of the shared library.
    """
    options = ["-std=c++17", "-O3", "-march=native", "-fopenmp", "-fPIC", *flags]
    options += [f"-I{folder}" for folder in (HEADERS, *include)]
    text = subprocess.run(
        ["g++", *options, "-E", "-P", str(source)], check=True, stdout=subprocess.PIPE
    ).stdout  # errors go to the screen
    name = hashlib.sha256(text + " ".join(options).encode()).hexdigest()[:16]
    library = CACHE / f"{Path(source).stem}-{name}.so"
    if library.exists():
        return library
    CACHE.mkdir(parents=True, exist_ok=True)
    fresh = library.with_suffix(f".{os.getpid()}.tmp")  # another process may compile it too
    subprocess.run(["g++", *options, "-shared", "-o", str(fresh), str(source)], check=True)
    fresh.replace(library)
    return library


class NativeSimulator(BaseSimulator):
    """Plays a C++ struct (see ``native/game.hpp``) on all processor cores.

    A state is the bytes of the struct, so copying a game is a memory copy.
    Subclass it to give the heads names or to compute ``settings`` from
    friendlier arguments.

    Args:
        source: C++ file of the game.
        settings: Numbers handed to ``reset`` of every game.
        include: More folders with headers.
        flags: More compiler flags.
        heads: Names of the choices, if there are several.
    """

    in_place = True

    def __init__(
        self,
        source: str | Path,
        settings: Sequence[float] = (),
        include: Sequence[Path] = (),
        flags: Sequence[str] = (),
        heads: Sequence[str] = (),
    ) -> None:
        self.library = ctypes.CDLL(str(compile_game(Path(source), include, flags)))
        shape = torch.zeros(68, dtype=torch.long)
        self._call("shape", shape)
        self.bytes, self.num_players, self.observation_size, count = shape[:4].tolist()
        options = shape[4 : 4 + count].tolist()
        names = heads or [f"head{number}" for number in range(count)]
        many = Discrete(**dict(zip(names, options, strict=True)))
        self.action_space = Discrete(options[0]) if count == 1 else many
        self.settings = torch.tensor([*settings, 0.0], dtype=torch.float64)

    def _call(self, name: str, *arguments: torch.Tensor | int) -> None:
        convert = [
            ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int64(a)
            for a in arguments
        ]
        getattr(self.library, f"game_{name}")(*convert)

    def _ask(
        self, name: str, state: State, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        answer = torch.empty((len(state), *shape), dtype=dtype)
        self._call(name, len(state), state.raw, answer)
        return answer

    def initial(self, draw: Draw) -> State:
        """Calls ``reset``."""
        raw = torch.empty((len(draw.key), self.bytes), dtype=torch.uint8)
        self._call("reset", len(raw), raw, draw.key, self.settings)
        return State(raw=raw)

    def transition(
        self, state: State, action: torch.Tensor, draw: Draw
    ) -> tuple[State, torch.Tensor]:
        """Calls ``step``, which changes the games where they are."""
        reward = torch.empty((len(state), self.num_players), dtype=torch.float32)
        self._call("step", len(state), state.raw, draw.key, action.contiguous(), reward)
        return State(raw=state.raw), reward

    def done(self, state: State) -> torch.Tensor:
        """Calls ``done``."""
        return self._ask("done", state, (), torch.bool)

    def active(self, state: State) -> torch.Tensor:
        """Calls ``active``."""
        return self._ask("active", state, (self.num_players,), torch.bool)

    def legal(self, state: State) -> torch.Tensor:
        """Calls ``legal``."""
        shape = (self.num_players, self.action_space.size)
        return self._ask("legal", state, shape, torch.bool)

    def observe(self, state: State) -> torch.Tensor:
        """Calls ``observe``."""
        return self._ask("observe", state, (self.num_players, self.observation_size), torch.float32)
