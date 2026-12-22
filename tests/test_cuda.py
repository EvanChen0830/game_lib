"""The same games and the same learning with states or networks on the GPU."""

import pytest
import torch

from game_lib.agent import UniformAgent
from game_lib.cfr import (
    DREAM,
    ESCHER,
    DeepCFR,
    DeepDiscountedCFRPlus,
    ExternalSampling,
    MonteCarloCFR,
    NetworkValue,
    OutcomeSampling,
    Rollout,
    TabularValue,
)
from game_lib.core import Arena
from game_lib.marl import PPO
from game_lib.model import MLP
from game_lib.simulator import Fishery, KuhnPoker, LeducPoker, Pursuit
from game_lib.trainer import Role, Trainer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("kind", [KuhnPoker, LeducPoker, Pursuit])
def test_games_are_the_same_on_both_devices(kind):
    game = kind()
    agents = [UniformAgent(game.action_space)] * game.num_players
    here, there = (Arena(game, device=d).play(agents, 500, seed=1) for d in ("cpu", "cuda"))
    assert torch.equal(here, there.cpu())


@pytest.mark.parametrize("games_on", ["cpu", "cuda"])
def test_cfr_and_ppo_learn_with_networks_on_the_gpu(games_on):
    game = Fishery(boats=2, seasons=10)
    size = game.action_space.size
    cfr = DeepCFR(
        game.action_space, lambda: MLP(2, size, 16), Rollout(horizon=4), games=64, steps=10,
        device="cuda",
    )
    ppo = PPO(
        game.action_space, lambda: MLP(2, size, 16), lambda: MLP(2, 1, 16), games=64, device="cuda"
    )
    roles = [Role("cfr", [0], cfr), Role("ppo", [1], ppo)]
    metrics = Trainer(game, roles, device=games_on, on_round=[]).fit(2)
    assert metrics["cfr/samples"] > 0
    assert cfr.versions[-1].centre.device.type == "cuda"


@pytest.mark.parametrize("games_on", ["cpu", "cuda"])
@pytest.mark.parametrize("name", ["DREAM", "ESCHER", "PDCFR+", "policy network", "table"])
def test_sampling_methods_work_across_devices(name, games_on):
    game = KuhnPoker()
    space, net = game.action_space, lambda: MLP(11, 2, 16)
    value_net = lambda: MLP(*NetworkValue.sizes(game), 16)
    deep = {"games": 64, "steps": 5, "device": "cuda"}
    baseline = NetworkValue(value_net, steps=5, device="cuda")
    methods = {
        "DREAM": lambda: DREAM(space, net, value_net, holdout=0.2, **deep),
        "ESCHER": lambda: ESCHER(space, net, value_net, value_games=64, **deep),
        "PDCFR+": lambda: DeepDiscountedCFRPlus(
            space, net, OutcomeSampling(0.6, baseline), predictive=True, **deep
        ),
        "policy network": lambda: DeepCFR(space, net, ExternalSampling(), policy_fn=net, **deep),
        "table": lambda: MonteCarloCFR(space, OutcomeSampling(0.6, TabularValue()), 64),
    }
    trainer = Trainer(game, [Role("both", [0, 1], methods[name]())], device=games_on, on_round=[])
    trainer.fit(3)
    assert trainer.arena.play(trainer.agents(), 50, seed=0).isfinite().all()
