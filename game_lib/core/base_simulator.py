"""The interface of an environment."""

from abc import ABC, abstractmethod

import torch

from game_lib.core.random import GAME, Draw, derive, mix, pick, stream
from game_lib.core.space import ActionSpace
from game_lib.core.state import State


class BaseSimulator(ABC):
    """Rules of a game for several players, played in batches.

    A simulator holds rules, never a running game: ``step`` maps a state to a
    new state. That one property serves both families of learners. Regret
    minimisation copies a state and tries every action on it; reinforcement
    learning just keeps stepping.

    A new game is a subclass with four methods (``initial``, ``transition``,
    ``observe``, ``done``). Override ``active`` when players take turns,
    ``legal`` when some actions are forbidden, ``privileged`` when a critic may
    see more than the players.

    Attributes:
        num_players: Number of seats.
        action_space: What a player chooses. Seats with fewer options forbid the rest in ``legal``.
        observation_size: Numbers a player sees. If one policy plays several seats and
            should tell them apart, the observation has to say which seat it is.
        in_place: Whether ``transition`` changes the tensors of the state it is given instead of
            making new ones. It then gets a copy whenever somebody still needs the old state.
            Worth it for games with large states.
    """

    num_players: int
    action_space: ActionSpace
    observation_size: int
    in_place: bool = False

    @abstractmethod
    def initial(self, draw: Draw) -> State:
        """Deals new games.

        Args:
            draw: Random numbers; ``draw(k)`` has shape ``[N, k]``. ``len(draw.key)`` is ``N``.

        Returns:
            The first state of ``N`` games.
        """

    @abstractmethod
    def transition(
        self, state: State, action: torch.Tensor, draw: Draw
    ) -> tuple[State, torch.Tensor]:
        """Plays one step of unfinished games.

        Args:
            state: ``N`` games.
            action: Actions of all seats, shape ``[N, P, dims]``; those of seats that are
                not active mean nothing.
            draw: Random numbers of this step.

        Returns:
            The next states, and the reward of every seat, shape ``[N, P]``.
        """

    @abstractmethod
    def observe(self, state: State) -> torch.Tensor:
        """What every seat sees, shape ``[N, P, observation_size]``."""

    @abstractmethod
    def done(self, state: State) -> torch.Tensor:
        """Which games are over, shape ``[N]``, dtype bool."""

    def active(self, state: State) -> torch.Tensor:
        """Which seats decide now, shape ``[N, P]``. Default: all at the same time."""
        return torch.ones(len(state), self.num_players, dtype=torch.bool, device=state.device)

    def legal(self, state: State) -> torch.Tensor:
        """Which options are allowed, shape ``[N, P, action_space.size]``. Default: all."""
        shape = (len(state), self.num_players, self.action_space.size)
        return torch.ones(shape, dtype=torch.bool, device=state.device)

    def privileged(self, state: State) -> torch.Tensor:
        """What a central critic sees in training, shape ``[N, any]``. Default: all observations."""
        return self.observe(state).flatten(1)

    def reset(self, games: int, seed: int, device: torch.device | str = "cpu") -> State:
        """Deals games whose whole future follows from ``seed``.

        Args:
            games: Number of games.
            seed: Seed of the batch.
            device: Where the states live.

        Returns:
            The first states, with their random streams.
        """
        numbers = torch.arange(games, device=device)
        seeds = mix(numbers + derive(seed))
        clock = torch.zeros_like(seeds)
        return self.initial(stream(seeds, clock, GAME)).replace(seed=seeds, clock=clock + 1)

    def step(
        self, state: State, action: torch.Tensor, consume: bool = False
    ) -> tuple[State, torch.Tensor]:
        """Plays one step of unfinished games; see ``transition``.

        Args:
            state: ``N`` games.
            action: Shape ``[N, P, dims]``.
            consume: The caller does not need ``state`` any more, so it may be overwritten.

        Returns:
            The next states, and the reward of every seat, shape ``[N, P]``.
        """
        if self.in_place and not consume:
            state = state.clone()
        draw = stream(state.seed, state.clock, GAME)
        after, reward = self.transition(state, action, draw)
        return after.replace(seed=state.seed, clock=state.clock + 1), reward

    def reseed(self, state: State, seed: int) -> State:
        """Gives games another future; games with equal seeds still share theirs."""
        return state.replace(seed=mix(state.seed + derive(seed)))


class BaseTreeSimulator(BaseSimulator):
    """A game whose luck can be listed, so that it can also be solved exactly.

    Instead of drawing random numbers, a subclass names the outcomes of every
    move of nature and their probabilities. Playing, sampling and enumerating
    the whole game then follow from the same rules.
    """

    @abstractmethod
    def root(self, games: int, device: torch.device | str) -> State:
        """Returns ``games`` copies of the state before anything happened."""

    @abstractmethod
    def apply(self, state: State, action: torch.Tensor) -> tuple[State, torch.Tensor]:
        """Plays one step without luck; arguments and results as in ``transition``."""

    def chance(self, state: State) -> torch.Tensor:
        """Probabilities of nature's outcomes now, shape ``[N, K]``.

        A row of zeros means that nature does not move. Default: it never does.
        """
        return torch.zeros(len(state), 1, device=state.device)

    def apply_chance(self, state: State, outcome: torch.Tensor) -> State:
        """Applies nature's outcomes, shape ``[N]``, to games in which it moves."""
        raise NotImplementedError("a game with chance needs apply_chance")

    def initial(self, draw: Draw) -> State:
        """Deals by playing nature's first moves."""
        return self._nature(self.root(len(draw.key), draw.key.device), draw)

    def transition(
        self, state: State, action: torch.Tensor, draw: Draw
    ) -> tuple[State, torch.Tensor]:
        """Plays the players' step, then nature's moves."""
        after, reward = self.apply(state, action)
        return self._nature(after, draw), reward

    def _nature(self, state: State, draw: Draw) -> State:
        while True:
            chances = self.chance(state)  # [N, K]
            rows = (chances.sum(-1) > 0).nonzero()[:, 0]
            if not len(rows):
                return state
            outcome = pick(chances[rows], draw(1)[rows, 0])
            state = state.put(rows, self.apply_chance(state[rows], outcome))
