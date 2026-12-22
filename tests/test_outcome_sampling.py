"""Estimators that play every game once, against exact regrets."""

import pytest
import torch
from exact import Twice, random_strategy, summed

from game_lib.agent import RuleAgent
from game_lib.cfr import GameTree, NetworkValue, OutcomeSampling, TabularValue, ValueSampling
from game_lib.core import Arena, Discrete
from game_lib.model import MLP
from game_lib.simulator import KuhnPoker, LeducPoker, OneShotGame


def network(game):
    return NetworkValue(lambda: MLP(*NetworkValue.sizes(game), 32), steps=100)


BASELINES = {
    "none": lambda game: None,
    "tabular": lambda game: TabularValue(),
    "network": network,
}


@pytest.mark.parametrize("baseline", BASELINES)
@pytest.mark.parametrize(
    ("game", "seat"),
    [(KuhnPoker(), 0), (LeducPoker(), 1), (Twice(), 0), (Twice(), 2)],
    ids=["kuhn", "leduc", "simultaneous-first", "simultaneous-last"],
)
def test_outcome_sampling_is_unbiased(game, seat, baseline):
    tree, games = GameTree(game), 20_000
    strategy, arena = random_strategy(tree, 1), Arena(game)
    agents = [tree.agent(strategy)] * game.num_players
    estimator = OutcomeSampling(0.6, BASELINES[baseline](game))
    for seed in range(2):  # the baseline learns
        estimator.estimate(arena, agents, seat, games, seed)
    batch, _ = estimator.estimate(arena, agents, seat, games, seed=2)
    found, error = summed(tree, batch, games)
    exact = tree.regrets(strategy) * (tree.owner == seat)[:, None]
    # The constant is for situations so rare that they hardly occur in the samples.
    assert ((found - exact).abs() <= 5 * error + 5e-3).all()


@pytest.mark.parametrize("game", [LeducPoker(), Twice()], ids=["leduc", "simultaneous"])
def test_a_baseline_takes_noise_out(game):
    tree, arena = GameTree(game), Arena(game)
    agents = [tree.agent(random_strategy(tree, 1))] * game.num_players
    plain, helped = OutcomeSampling(0.6), OutcomeSampling(0.6, TabularValue())
    for seed in range(6):
        before = plain.estimate(arena, agents, 0, 10_000, seed)[1]["label_spread"]
        after = helped.estimate(arena, agents, 0, 10_000, seed)[1]["label_spread"]
    assert after < 0.85 * before


@pytest.mark.parametrize("baseline", ["none", "tabular"])
def test_every_head_is_measured_against_the_policy_of_the_others(baseline):
    space = Discrete(a=3, b=2)
    table = torch.randn(3, 2, 3, 2, 2, generator=torch.Generator().manual_seed(0))
    first, second = torch.tensor([0.2, 0.5, 0.3]), torch.tensor([0.9, 0.1])
    game = OneShotGame(2, space, lambda x: table[x[:, 0, 0], x[:, 0, 1], x[:, 1, 0], x[:, 1, 1]])
    agent = RuleAgent(lambda seen, legal: torch.cat([first, second]).expand(len(seen), -1))
    estimator = OutcomeSampling(0.6, BASELINES[baseline](game))
    for seed in range(6):
        batch, _ = estimator.estimate(Arena(game), [agent] * 2, 0, 100_000, seed)
    worth = torch.einsum("abcd,c,d->ab", table[..., 0], first, second)
    exact = torch.cat([worth @ second, first @ worth]) - first @ worth @ second
    error = batch["regret"].std(0) / 100_000**0.5
    assert ((batch["regret"].mean(0) - exact).abs() < 5 * error).all()


def test_regrets_read_off_an_exact_value_are_right():
    # The learner plays at random, so each information set is met as often as that leads there.
    tree, arena, games, seat = GameTree(LeducPoker()), Arena(LeducPoker()), 20_000, 0
    strategy = random_strategy(tree, 1)
    estimator = ValueSampling(TabularValue(), games)
    for seed in range(12):
        batch, _ = estimator.estimate(arena, [tree.agent(strategy)] * 2, seat, games, seed)
    found, error = summed(tree, batch, games)
    mine = (tree.owner == seat)[:, None]
    exact = tree.regrets(strategy) * mine * tree.own_reach(tree.uniform())[:, None]
    assert ((found - exact).abs() <= 5 * error + 1e-2).all()
    assert float((found - exact).norm() / exact.norm()) < 0.1
