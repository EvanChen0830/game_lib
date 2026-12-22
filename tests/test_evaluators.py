"""Distances from equilibrium, and agents against other agents."""

import copy

import pytest
import torch
from exact import Twice, random_strategy

from game_lib.agent import MixtureAgent, UniformAgent
from game_lib.cfr import DeepCFR, ExternalSampling, GameTree
from game_lib.core import Arena, Discrete
from game_lib.evaluator import (
    BestResponseEvaluator,
    CCEEvaluator,
    CrossPlayEvaluator,
    NashConvEvaluator,
    PayoffEvaluator,
    ProgressEvaluator,
)
from game_lib.marl import PPO
from game_lib.model import MLP
from game_lib.simulator import KuhnPoker, OneShotGame
from game_lib.trainer import Frozen, Role, Trainer

KUHN = KuhnPoker()
WORTH = torch.tensor([[6.0, 2], [7, 0]])  # game of chicken: swerve or go straight
CHICKEN = OneShotGame(
    2, Discrete(2), lambda a: torch.stack([WORTH[a[:, 0, 0], a[:, 1, 0]],
                                           WORTH[a[:, 1, 0], a[:, 0, 0]]], -1)
)


def crossing():
    """One of the two is drawn to swerve, the other goes straight."""
    tree = GameTree(CHICKEN)
    first = torch.where((tree.owner == 0)[:, None], torch.eye(2)[0], torch.eye(2)[1]).double()
    return tree, [first, 1 - first]


def test_a_common_plan_is_judged_as_a_whole():
    tree, plan = crossing()
    # Following the plan pays (2 + 7) / 2; swerving always pays (2 + 6) / 2.
    assert tree.cce_gaps(plan, [1, 1]) == pytest.approx([-0.5, -0.5])
    # Drawn separately, the same strategies pay (6 + 2 + 7 + 0) / 4, and swerving pays more.
    agents = [MixtureAgent([tree.agent(table) for table in plan], [1, 1])] * 2
    assert tree.nash_conv(tree.strategy(agents)) == pytest.approx(2 * 0.25)


def test_mixtures_can_draw_together():
    tree, plan = crossing()
    agents = [MixtureAgent([tree.agent(t) for t in plan], [1, 1], together=True)] * 2
    found = PayoffEvaluator(20_000).evaluate(Arena(CHICKEN), agents, seed=0)
    assert abs(found["payoff_0"] - 4.5) < 4 * found["payoff_0_se"]
    assert CCEEvaluator(tree).evaluate(Arena(CHICKEN), agents, 0)["cce_gap_0"] == pytest.approx(
        -0.5
    )
    apart = [MixtureAgent(agents[0].members, [1, 1])] * 2
    found = PayoffEvaluator(20_000).evaluate(Arena(CHICKEN), apart, seed=0)
    assert abs(found["payoff_0"] - 3.75) < 4 * found["payoff_0_se"]


def test_one_strategy_is_a_plan_too():
    tree = GameTree(Twice())
    strategy = random_strategy(tree, 0)
    assert sum(tree.cce_gaps([strategy], [3])) == pytest.approx(tree.nash_conv(strategy))


def test_in_a_zero_sum_game_the_gaps_add_up_to_the_nash_conv_of_the_average():
    tree = GameTree(KUHN)
    method = lambda: DeepCFR(
        KUHN.action_space, lambda: MLP(11, 2, 16), ExternalSampling(), games=200, steps=20
    )
    trainer = Trainer(
        KUHN, [Role("a", [0], method()), Role("b", [1], method())], on_round=[],
        evaluators=[NashConvEvaluator(tree), NashConvEvaluator(tree, "newest"), CCEEvaluator(tree)],
    )
    metrics = trainer.fit(5)
    gaps = metrics["cce_gap_0"] + metrics["cce_gap_1"]
    assert gaps == pytest.approx(metrics["nash_conv"], abs=1e-5)
    assert metrics["nash_conv_newest"] != metrics["nash_conv"]


def test_a_learned_newcomer_finds_the_gap_of_a_common_plan():
    tree, plan = crossing()
    plan = [plan[0], tree.uniform()]
    agents = [MixtureAgent([tree.agent(t) for t in plan], [1, 1], together=True)] * 2
    newcomer = lambda rate: lambda: PPO(
        CHICKEN.action_space, lambda: MLP(2, 2, 16), lambda: MLP(2, 1, 16), games=256,
        entropy=0.0, optimizer_fn=lambda p: torch.optim.Adam(p, rate),
    )
    evaluator = BestResponseEvaluator(
        [newcomer(1e-6), newcomer(1e-2)], seats=[0], rounds=25, games=20_000, play="together"
    )
    found = evaluator.evaluate(Arena(CHICKEN), agents, seed=0)
    assert found["best_0"] == 1  # the one that learns
    exact = tree.cce_gaps(plan, [1, 1])[0]
    assert exact - 0.1 < found["gain_0"] < exact + 4 * found["gain_0_se"]


def test_newcomers_need_not_learn():
    tree, plan = crossing()
    both = [tree.agent(plan[0])] * 2  # seat 0 swerves, seat 1 goes straight
    straight = lambda: Frozen(tree.agent(plan[1]))
    found = BestResponseEvaluator([straight], seats=[0], games=10).evaluate(
        Arena(CHICKEN), both, seed=0
    )
    assert found["gain_0"] == pytest.approx(0 - 2)


def test_progress_compares_with_the_last_evaluation():
    agent = PPO(CHICKEN.action_space, lambda: MLP(2, 2, 16), lambda: MLP(2, 1, 16), games=64)
    trainer = Trainer(
        CHICKEN, [Role("both", [0, 1], agent)], on_round=[],
        evaluators=[ProgressEvaluator([0, 1], games=500)],
    )
    assert "progress_0" not in trainer.fit(1)
    old = copy.deepcopy(trainer.agents())
    metrics = trainer.fit(2)
    table = [trainer.agents()[0], old[1]]
    seed = 11
    gain = trainer.arena.play(table, 40_000, seed) - trainer.arena.play(old, 40_000, seed)
    assert metrics["progress_0"] == pytest.approx(
        float(gain[:, 0].mean()), abs=5 * metrics["progress_0_se"] + 1e-9
    )


def test_cross_play_puts_one_agent_among_strangers():
    tree, arena = GameTree(KUHN), Arena(KUHN)
    mine = [tree.agent(random_strategy(tree, 0))] * 2
    uniform = [UniformAgent(KUHN.action_space)] * 2
    evaluator = CrossPlayEvaluator({"uniform": uniform}, seats=[1], games=50_000)
    found = evaluator.evaluate(arena, mine, seed=0)
    exact = float(tree.values(tree.strategy([uniform[0], mine[1]]))[1])
    assert abs(found["among_uniform_1"] - exact) < 4 * found["among_uniform_1_se"]
