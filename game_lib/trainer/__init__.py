"""Training loops."""

from game_lib.core.base_method import Frozen
from game_lib.core.base_trainer import BaseTrainer as Trainer
from game_lib.core.base_trainer import Role, print_round
from game_lib.trainer.league import LeagueTrainer

__all__ = ["Frozen", "LeagueTrainer", "Role", "Trainer", "print_round"]
