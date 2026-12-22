"""The training loop."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from game_lib.core.arena import Arena, Utility
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_evaluator import BaseEvaluator
from game_lib.core.base_method import BaseMethod
from game_lib.core.base_simulator import BaseSimulator
from game_lib.core.random import derive
from game_lib.storage.run_folder import RunFolder


@dataclass
class Role:
    """A kind of player.

    Attributes:
        name: Used in the log and to refer to the role.
        seats: The seats it plays; they share one policy.
        method: How it learns (``Frozen(agent)``: it does not).
        utility: What it wants, ``(reward, before, after) -> utility``, all of shape
            ``[N, P]``. ``None``: the game's reward.
    """

    name: str
    seats: Sequence[int]
    method: BaseMethod
    utility: Utility | None = None


def print_round(number: int, metrics: dict[str, float]) -> None:
    """Prints one line per round."""
    print(f"round {number} | " + "  ".join(f"{k} {v:.4g}" for k, v in metrics.items()), flush=True)


class BaseTrainer:
    """Lets several roles learn in one game, each by its own method.

    The loop is fixed; three decisions are open, each either as a function
    argument or as a method to override: who learns in a round (``schedule``),
    whom a learner meets (``opponent``), and when to stop (``early_stop_fn``).

    Args:
        simulator: The game.
        roles: Every seat must belong to exactly one role.
        seed: Every random number of the run follows from it.
        schedule: ``round -> names`` of the roles that learn, in that order.
        opponent: ``(learner, role) -> agent`` that plays ``role`` while ``learner`` learns.
        evaluators: Measurements of the results.
        evaluate_every: Rounds between measurements.
        folder: Where to log and to store checkpoints.
        on_round: Called with ``(round, metrics)``, e.g. ``lambda t, m: wandb.log(m, step=t)``.
        early_stop_fn: ``metrics -> bool``.
        device: Where the games live.
    """

    def __init__(
        self,
        simulator: BaseSimulator,
        roles: Sequence[Role],
        seed: int = 0,
        schedule: Callable[[int], Sequence[str]] | None = None,
        opponent: Callable[[str, Role], BaseAgent] | None = None,
        evaluators: Sequence[BaseEvaluator] = (),
        evaluate_every: int = 1,
        folder: RunFolder | None = None,
        on_round: Sequence[Callable[[int, dict[str, float]], None]] = (print_round,),
        early_stop_fn: Callable[[dict[str, float]], bool] = lambda metrics: False,
        device: torch.device | str = "cpu",
    ) -> None:
        self.simulator, self.seed, self.folder = simulator, seed, folder
        self.roles = {role.name: role for role in roles}
        self.evaluators, self.evaluate_every = evaluators, evaluate_every
        self.on_round, self.early_stop_fn = on_round, early_stop_fn
        self.schedule = schedule or self.schedule
        self.opponent = opponent or self.opponent
        self.round = 0
        utility = {s: role.utility for role in roles for s in role.seats if role.utility}
        self.arena = Arena(simulator, utility, device)
        seats = sorted(seat for role in roles for seat in role.seats)
        if seats != list(range(simulator.num_players)):
            raise ValueError(f"every seat needs exactly one role; the roles cover {seats}")

    def schedule(self, round_number: int) -> Sequence[str]:
        """Who learns in a round. Default: every learning role once, in the given order."""
        return [name for name, role in self.roles.items() if role.method.learns]

    def opponent(self, learner: str, role: Role) -> BaseAgent:
        """Who plays ``role`` while ``learner`` learns. Default: its newest policy."""
        return role.method.acting()

    def _seat(self, choose: Callable[[Role], BaseAgent]) -> list[BaseAgent]:
        """Asks for one agent per role and puts it into the role's seats."""
        agents: dict[int, BaseAgent] = {}
        for role in self.roles.values():
            agents |= dict.fromkeys(role.seats, choose(role))
        return [agents[seat] for seat in range(len(agents))]

    def agents(self, play: str = "average") -> list[BaseAgent]:
        """The trained agent of every seat.

        Args:
            play: ``"average"``: the result of every method; ``"newest"``: its newest policy;
                ``"together"``: all rounds, with one round per game for all seats.
        """
        choose = {
            "average": lambda role: role.method.result(),
            "newest": lambda role: role.method.acting(),
            "together": lambda role: role.method.rounds(),
        }
        return self._seat(choose[play])

    def learn(self, name: str) -> dict[str, float]:
        """Gives one role one turn of learning."""
        learner = self.roles[name]
        agents = self._seat(
            lambda role: role.method.acting() if role is learner else self.opponent(name, role)
        )
        number = list(self.roles).index(name)
        seed = derive(self.seed, 1, self.round, number)
        batch, seen = learner.method.collect(self.arena, agents, learner.seats, seed)
        learned = learner.method.update(batch, seed)
        return {f"{name}/{key}": float(value) for key, value in {**seen, **learned}.items()}

    def evaluate(self) -> dict[str, float]:
        """Runs all evaluators on the trained agents, always on the same test games."""
        agents = {play: self.agents(play) for play in {e.play for e in self.evaluators}}
        seed = derive(self.seed, 2)
        results = [e.evaluate(self.arena, agents[e.play], seed) for e in self.evaluators]
        return {key: value for result in results for key, value in result.items()}

    def fit(self, rounds: int, resume: bool = False) -> dict[str, float]:
        """Trains up to a round.

        Args:
            rounds: Last round.
            resume: Go on from the folder's last checkpoint, if there is one.

        Returns:
            Metrics of the last round.

        Raises:
            FileExistsError: If the folder holds a run and ``resume`` is off.
        """
        if self.folder and self.folder.has("last") and self.round == 0:
            if not resume:
                raise FileExistsError(f"{self.folder.path} holds a run; resume it or use another")
            self.load_state_dict(self.folder.load("last"))
        metrics: dict[str, float] = {}
        while self.round < rounds:
            self.round += 1
            metrics = {}
            for name in self.schedule(self.round):
                metrics |= self.learn(name)
            if self.evaluators and self.round % self.evaluate_every == 0:
                metrics |= self.evaluate()
            if self.folder:
                self.folder.log(self.round, metrics)
                self.folder.save(self.state_dict(), metrics)
            for call in self.on_round:
                call(self.round, metrics)
            if self.early_stop_fn(metrics):
                break
        return metrics

    def state_dict(self) -> dict:
        """The round and every role's method."""
        methods = {name: role.method.state_dict() for name, role in self.roles.items()}
        return {"round": self.round, "methods": methods}

    def load_state_dict(self, state: dict) -> None:
        """Inverse of ``state_dict``."""
        self.round = state["round"]
        for name, role in self.roles.items():
            role.method.load_state_dict(state["methods"][name])
