"""The methods that learn from samples: do they solve a known game, and can they be resumed?"""

import pytest
import torch
from exact import random_strategy

from game_lib.agent import MixtureAgent, NetworkAgent, UniformAgent, fingerprint
from game_lib.cfr import (
    DREAM,
    ESCHER,
    DeepCFR,
    DeepDiscountedCFRPlus,
    ExternalSampling,
    GameTree,
    MonteCarloCFR,
    NetworkValue,
    OutcomeSampling,
    Rollout,
    TabularValue,
    ValueSampling,
    formulas,
)
from game_lib.cfr.average import own_play
from game_lib.core import Arena, Discrete
from game_lib.model import MLP, TwoHotModel
from game_lib.simulator import KuhnPoker, OneShotGame
from game_lib.storage import RunFolder
from game_lib.trainer import Role, Trainer

GAME = KuhnPoker()
SPACE = GAME.action_space
TREE = GameTree(GAME)


def net():
    return MLP(11, 2, 32)


def value_net():
    return MLP(*NetworkValue.sizes(GAME), 32)


def two_hot():
    return TwoHotModel(11, 2, lambda inputs, outputs: MLP(inputs, outputs, 32))


def baseline():
    return OutcomeSampling(0.6, NetworkValue(value_net, steps=60))


def monte_carlo(estimator, **settings):
    return MonteCarloCFR(SPACE, estimator, 500, **settings)


TABLES = {
    "external": lambda: monte_carlo(ExternalSampling()),
    "outcome": lambda: monte_carlo(OutcomeSampling(0.6)),
    "outcome with baseline": lambda: monte_carlo(OutcomeSampling(0.6, TabularValue())),
    "linear": lambda: monte_carlo(OutcomeSampling(0.6, TabularValue()), **formulas.linear()),
    "plus": lambda: monte_carlo(ExternalSampling(), **formulas.plus()),
    "value": lambda: monte_carlo(ValueSampling(TabularValue(), 500)),
}
NETWORKS = {
    "policy network": lambda **s: DeepCFR(SPACE, net, ExternalSampling(), policy_fn=net, **s),
    "two hot": lambda **s: DeepCFR(SPACE, two_hot, ExternalSampling(), holdout=0.1, **s),
    "DREAM": lambda **s: DREAM(SPACE, net, value_net, **s),
    "ESCHER": lambda **s: ESCHER(SPACE, net, value_net, value_games=500, **s),
    "DCFR+": lambda **s: DeepDiscountedCFRPlus(SPACE, net, baseline(), **s),
    "PDCFR+": lambda **s: DeepDiscountedCFRPlus(SPACE, net, baseline(), predictive=True, **s),
}


def train(method, rounds, **settings):
    trainer = Trainer(GAME, [Role("both", [0, 1], method)], on_round=[], **settings)
    trainer.fit(rounds)
    return trainer


@pytest.mark.parametrize("name", TABLES)
def test_tables_solve_kuhn(name):
    trainer = train(TABLES[name](), 80)
    strategy = TREE.strategy(trainer.agents())
    assert TREE.nash_conv(strategy) < 0.12  # uniform play: 0.92
    assert float(TREE.values(strategy)[0]) == pytest.approx(-1 / 18, abs=0.04)


@pytest.mark.parametrize("name", NETWORKS)
def test_networks_learn_kuhn(name):
    trainer = train(NETWORKS[name](games=1000, steps=120), 9)
    assert TREE.nash_conv(TREE.strategy(trainer.agents())) < 0.4


@pytest.mark.parametrize("name", [*NETWORKS, "outcome with baseline"])
def test_a_resumed_run_equals_an_unbroken_one(name, tmp_path):
    make = TABLES.get(name) or (lambda: NETWORKS[name](games=64, steps=5))
    whole = train(make(), 4)
    train(make(), 2, folder=RunFolder(tmp_path / "run"))
    second = Trainer(GAME, [Role("both", [0, 1], make())], folder=RunFolder(tmp_path / "run"),
                     on_round=[])
    second.fit(4, resume=True)
    for play in ("average", "newest"):
        assert torch.equal(TREE.strategy(whole.agents(play)), TREE.strategy(second.agents(play)))


def test_own_play_shows_the_average_strategy():
    # Rows of several policies, put together, must average to the strategy that plays like the
    # mixture of these policies.
    tables = [random_strategy(TREE, seed) for seed in (1, 2)]
    parts = [own_play(Arena(GAME), [TREE.agent(t)] * 2, [0, 1], 100_000, 5) for t in tables]
    seen = {name: torch.cat([part[name] for part in parts]) for name in parts[0]}
    exact = TREE.strategy([MixtureAgent([TREE.agent(t) for t in tables], [1, 1])] * 2)
    policy, _ = TREE.agent(exact).policy(seen["observation"], seen["legal"], None)
    error = torch.zeros(12, 2, dtype=torch.float64)
    place = torch.searchsorted(TREE.keys, fingerprint(seen["observation"]))
    error.index_add_(0, place, (seen["policy"] - policy).double())
    count = torch.bincount(place, minlength=12)[:, None]
    assert (error.abs() / count).max() < 0.01


def test_situations_that_never_came_up_are_played_evenly():
    method = monte_carlo(ExternalSampling())
    train(method, 1)
    unseen, legal = torch.full((1, 11), 7.0), torch.tensor([[True, True]])
    assert method.acting().policy(unseen, legal, None)[0].tolist() == [[0.5, 0.5]]


def test_the_policy_network_is_the_result():
    method = NETWORKS["policy network"](games=64, steps=5)
    assert isinstance(method.result(), UniformAgent)
    train(method, 2)
    assert isinstance(method.result(), NetworkAgent)
    assert method.result().model is method.result().model  # fitted once per round


def test_holdout_and_labels():
    method = DeepCFR(
        SPACE, net, ExternalSampling(), games=200, steps=20, holdout=0.25,
        label=lambda regret: regret.clamp(-0.5, 0.5),
    )
    metrics = train(method, 2).fit(3)
    assert float(method.storage.columns["regret"].abs().max()) <= 0.5
    share = len(method.held_out) / (len(method.held_out) + len(method.storage))
    assert share == pytest.approx(0.25, abs=0.05)
    assert "both/explained_held_out" in metrics


def test_heads_of_very_different_size_are_both_learned():
    large, small = torch.tensor([0.0, 100]), torch.tensor([0.01, 0])
    space = Discrete(a=2, b=2)
    game = OneShotGame(1, space, lambda x: large[x[..., 0]] + small[x[..., 1]])
    method = DeepCFR(space, lambda: MLP(1, 4, 16), Rollout(share=1.0), games=200, steps=100)
    Trainer(game, [Role("one", [0], method)], on_round=[]).fit(3)
    policy, _ = method.acting().policy(torch.ones(1, 1), torch.ones(1, 4) > 0, None)
    assert torch.allclose(policy, torch.tensor([[0.0, 1, 1, 0]]), atol=0.05)


def test_two_hot_learns_the_mean_of_rare_huge_targets():
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randint(2, (100_000, 1), generator=generator).float()
    rare = torch.rand(100_000, 1, generator=generator) < 0.02
    target = torch.where(rare, 40.0, 0.0) * inputs + torch.randn(100_000, 1, generator=generator)
    torch.manual_seed(0)
    model = TwoHotModel(1, 1, lambda i, o: MLP(i, o, 32), limit=100)
    model.prepare(inputs, target)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(600):
        rows = torch.randint(100_000, (4096,), generator=generator)
        loss = model.loss(inputs[rows], target[rows]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    found = model(torch.tensor([[0.0], [1.0]]))[:, 0]
    means = torch.stack([target[inputs == value].mean() for value in (0, 1)])
    assert torch.allclose(found, means, atol=0.15)
