"""A longer run: a league of opponents, a schedule, measurements and checkpoints.

Start it again and it goes on from the last checkpoint.
"""

from game_lib.agent import UniformAgent
from game_lib.cfr import DeepCFR, Rollout
from game_lib.evaluator import PayoffEvaluator
from game_lib.marl import PPO
from game_lib.model import MLP
from game_lib.simulator import Fishery
from game_lib.storage import RunFolder
from game_lib.trainer import LeagueTrainer, Role

game = Fishery(boats=3)
sees, size = game.observation_size, game.action_space.size

cfr = DeepCFR(
    game.action_space, lambda: MLP(sees, size, 64), Rollout(share=0.2, horizon=8, futures=2),
    games=256, steps=200, weight=lambda t: t,
)
ppo = PPO(game.action_space, lambda: MLP(sees, size, 64), lambda: MLP(sees, 1, 64), games=256)

trainer = LeagueTrainer(
    game,
    [
        Role("cfr", [0, 1], cfr),
        # This one also likes to see fish in the water.
        Role("ppo", [2], ppo, lambda reward, before, after: reward + 0.1 * after.fish[:, None]),
    ],
    reference=UniformAgent(game.action_space),
    schedule=lambda t: ["cfr", "ppo"] if t % 2 else ["ppo"],  # PPO learns twice as often
    evaluators=[PayoffEvaluator(2000)],
    evaluate_every=4,
    folder=RunFolder("runs/league", config={"boats": 3}),
)
trainer.fit(8, resume=True)
