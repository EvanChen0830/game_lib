"""Exact calculations, against published numbers and against brute force."""

import itertools

import pytest
import torch

from game_lib.agent import MixtureAgent, RuleAgent
from game_lib.cfr import (
    CFRPlus,
    DiscountedCFR,
    DiscountedCFRPlus,
    GameTree,
    LinearCFR,
    PredictiveCFRPlus,
    PredictiveDiscountedCFRPlus,
    TabularCFR,
)
from game_lib.core import Arena, Discrete
from game_lib.evaluator import NashConvEvaluator
from game_lib.simulator import KuhnPoker, LeducPoker, OneShotGame
from game_lib.trainer import Role, Trainer


@pytest.fixture(scope="module")
def kuhn():
    return GameTree(KuhnPoker())


@pytest.fixture(scope="module")
def leduc():
    return GameTree(LeducPoker())


def solve(tree, method, rounds, alternate=True):
    roles = [Role("both", [0, 1], method(tree))]
    if alternate:
        roles = [Role("first", [0], method(tree)), Role("second", [1], method(tree))]
    trainer = Trainer(tree.simulator, roles, on_round=[])
    trainer.fit(rounds)
    return tree.strategy(trainer.agents())


def test_sizes_and_uniform_play_match_published_numbers(kuhn, leduc):
    assert len(kuhn.keys) == 12
    assert len(leduc.keys) == 288
    # OpenSpiel's NashConv of uniform random play.
    assert kuhn.nash_conv(kuhn.uniform()) == pytest.approx(0.916667, abs=1e-6)
    assert leduc.nash_conv(leduc.uniform()) == pytest.approx(4.747222, abs=1e-6)


def test_best_response_equals_trying_every_pure_strategy(kuhn):
    strategy = kuhn.space.distribution(
        torch.randn(12, 2, generator=torch.Generator().manual_seed(0)).double(), kuhn.legal
    )
    for seat in (0, 1):
        mine = (kuhn.owner == seat).nonzero()[:, 0]
        best = -torch.inf
        for choice in itertools.product((0, 1), repeat=len(mine)):
            pure = strategy.clone()
            pure[mine] = torch.eye(2, dtype=torch.float64)[list(choice)]
            best = max(best, float(kuhn.values(pure)[seat]))
        assert kuhn.best_response(strategy, seat) == pytest.approx(best, abs=1e-12)


@pytest.mark.parametrize(
    ("method", "limit"),
    [
        (TabularCFR, 0.02),
        (CFRPlus, 0.005),
        (LinearCFR, 0.005),
        (DiscountedCFR, 0.005),
        (PredictiveCFRPlus, 0.001),
        (DiscountedCFRPlus, 0.005),
        (PredictiveDiscountedCFRPlus, 0.001),
    ],
)
def test_every_cfr_solves_kuhn(kuhn, method, limit):
    strategy = solve(kuhn, method, 200)
    assert kuhn.nash_conv(strategy) < limit
    assert float(kuhn.values(strategy)[0]) == pytest.approx(-1 / 18, abs=limit)


def test_seats_can_learn_at_the_same_time(kuhn):
    assert kuhn.nash_conv(solve(kuhn, CFRPlus, 300, alternate=False)) < 0.03


def test_leduc_has_the_published_value(leduc):
    strategy = solve(leduc, DiscountedCFR, 150)
    assert leduc.nash_conv(strategy) < 0.01
    assert float(leduc.values(strategy)[0]) == pytest.approx(-0.085606, abs=5e-4)


def test_simultaneous_moves_do_not_see_each_other():
    win = torch.tensor([[0.0, -1, 2], [1, 0, -1], [-2, 1, 0]])  # rock beats scissors twice
    game = OneShotGame(
        2, Discrete(3), lambda a: win[a[:, 0, 0], a[:, 1, 0]][:, None] * torch.tensor([1.0, -1])
    )
    tree = GameTree(game)
    strategy = solve(tree, PredictiveCFRPlus, 300)
    known = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64)
    assert torch.allclose(strategy, known.expand(2, -1), atol=1e-2)


def test_three_players_can_be_solved():
    # Each wants to differ from both others; payoffs are per player, not zero-sum.
    def payoff(action):
        choice = action[..., 0]
        same = (choice[:, :, None] == choice[:, None]).sum(-1) - 1
        return -same.float()

    tree = GameTree(OneShotGame(3, Discrete(3), payoff))
    roles = [Role(str(seat), [seat], TabularCFR(tree)) for seat in range(3)]
    trainer = Trainer(tree.simulator, roles, on_round=[])
    trainer.fit(300)
    assert tree.nash_conv(tree.strategy(trainer.agents())) < 0.05


def test_a_mixture_is_written_as_the_strategy_that_plays_like_it(kuhn):
    # Drawing a member per game, and playing the one table, must give the same chances to
    # every line of play; own reach is what makes them equal.
    generator = torch.Generator().manual_seed(1)
    tables = [
        kuhn.space.distribution(2 * torch.randn(12, 2, generator=generator).double(), kuhn.legal)
        for _ in range(3)
    ]
    weights = [0.5, 0.3, 0.2]
    mixture = MixtureAgent([kuhn.agent(table) for table in tables], weights)
    opponent = tables[0]
    mixed = kuhn.strategy([mixture, kuhn.agent(opponent)])
    mine = (kuhn.owner == 0)[:, None]
    parts = [kuhn.values(torch.where(mine, table, opponent))[0] for table in tables]
    expected = sum(w * float(v) for w, v in zip(weights, parts, strict=True))
    assert float(kuhn.values(mixed)[0]) == pytest.approx(expected, abs=1e-6)
    paid = Arena(kuhn.simulator).play([mixture, kuhn.agent(opponent)], 200_000, seed=0)[:, 0]
    assert abs(float(paid.mean()) - expected) < 4 * float(paid.std()) / 200_000**0.5


def test_any_agent_can_be_measured(kuhn):
    arena, space = Arena(kuhn.simulator), kuhn.space
    passive = RuleAgent(lambda seen, legal: space.greedy(-torch.arange(2.0) * legal, legal))
    metrics = NashConvEvaluator(kuhn).evaluate(arena, [passive, passive], seed=0)
    # Against a player who always passes, betting always wins the ante instead of half the time.
    assert metrics["nash_conv"] == pytest.approx(2.0, abs=1e-9)


def test_forgetful_observations_are_refused():
    class Forgetful(KuhnPoker):
        def observe(self, state):
            seen = super().observe(state)
            seen[..., 5:] = 0
            return seen

    with pytest.raises(ValueError, match="different depths"):
        GameTree(Forgetful())
