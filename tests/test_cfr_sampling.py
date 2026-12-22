"""Sampled regrets against exact ones."""

import pytest
import torch

from game_lib.agent import fingerprint
from game_lib.cfr import DeepCFR, ExternalSampling, GameTree, OnlineMirrorDescent, Rollout
from game_lib.core import Arena, Discrete
from game_lib.model import MLP
from game_lib.simulator import KuhnPoker, LeducPoker, OneShotGame
from game_lib.trainer import Role, Trainer


def random_strategy(tree, seed):
    generator = torch.Generator().manual_seed(seed)
    outputs = torch.randn(tree.legal.shape, generator=generator).double()
    return tree.space.distribution(outputs, tree.legal)


def summed(tree, batch, games):
    """Mean over games of the regrets that fell into each information set, and its error."""
    place = torch.searchsorted(tree.keys, fingerprint(batch["observation"]))
    total = torch.zeros_like(tree.uniform()).index_add_(0, place, batch["regret"].double())
    square = torch.zeros_like(total).index_add_(0, place, batch["regret"].double() ** 2)
    return total / games, square.sqrt() / games


@pytest.mark.parametrize("game", [KuhnPoker(), LeducPoker()], ids=["kuhn", "leduc"])
@pytest.mark.parametrize("seat", [0, 1])
def test_external_sampling_is_unbiased(game, seat):
    tree, games = GameTree(game), 20_000
    strategy = random_strategy(tree, 1)
    agents = [tree.agent(strategy)] * 2
    batch, _ = ExternalSampling().estimate(Arena(game), agents, seat, games, seed=2)
    found, error = summed(tree, batch, games)
    exact = tree.regrets(strategy) * (tree.owner == seat)[:, None]
    assert ((found - exact).abs() <= 5 * error + 1e-3).all()


@pytest.mark.parametrize("horizon", [None, 1])
def test_rollouts_measure_the_same_regrets(horizon):
    # A rollout meets an information set also as often as the learner itself plays there. Cut
    # after one step, the exact remaining value must give the same answer.
    tree, games, seat = GameTree(KuhnPoker()), 40_000, 0
    strategy = random_strategy(tree, 3)
    agents, arena = [tree.agent(strategy)] * 2, Arena(tree.simulator)

    def remaining(state):
        value = torch.zeros(len(state), 2)
        for turn in arena.run(table_of(state), agents):
            value[turn.rows] += turn.reward
        return value

    def table_of(state):
        table = arena.deal(agents, len(state), 0)
        table.state = state
        return table

    estimator = Rollout(share=1.0, horizon=horizon, valuation=remaining, futures=2)
    batch, metrics = estimator.estimate(arena, agents, seat, games, seed=4)
    found, error = summed(tree, batch, games)
    exact = tree.regrets(strategy) * tree.own_reach(strategy)[:, None]
    exact = exact * (tree.owner == seat)[:, None]
    assert ((found - exact).abs() <= 5 * error + 1e-3).all()
    assert 0 < metrics["signal_share"] < 1


def test_copies_share_their_luck():
    # Two options that do the same must have exactly the same value.
    game = OneShotGame(1, Discrete(2), lambda a: torch.zeros(len(a), 1))
    noisy = type("Noisy", (OneShotGame,), {
        "transition": lambda self, state, action, draw: (
            state.replace(over=torch.ones_like(state.over)), 5 * draw(1)
        )
    })(1, Discrete(2), game.payoff)
    tree_agent = GameTree(game).agent(GameTree(game).uniform())
    batch, _ = Rollout(share=1.0).estimate(Arena(noisy), [tree_agent], 0, 100, seed=0)
    assert (batch["regret"] == 0).all()


def test_two_heads_are_learned_side_by_side():
    # The payoff is a sum over the heads, so each head has its own best option.
    first, second = torch.tensor([0.0, 2, 1]), torch.tensor([3.0, 0])
    space = Discrete(a=3, b=2)
    game = OneShotGame(1, space, lambda x: first[x[..., 0]] + second[x[..., 1]])
    method = DeepCFR(space, lambda: MLP(1, 5, 16), Rollout(share=1.0), games=64, steps=100)
    trainer = Trainer(game, [Role("one", [0], method)], on_round=[])
    trainer.fit(3)
    policy = method.acting().policy(torch.ones(1, 1), torch.ones(1, 5, dtype=torch.bool), None)[0]
    assert torch.allclose(policy, torch.tensor([[0.0, 1, 0, 1, 0]]), atol=0.05)


@pytest.mark.parametrize("estimator", [ExternalSampling(), Rollout(share=1.0)],
                         ids=["external", "rollout"])
def test_deep_cfr_learns_kuhn(estimator):
    tree = GameTree(KuhnPoker())
    method = DeepCFR(tree.space, lambda: MLP(11, 2, 32), estimator, games=1024, steps=150)
    trainer = Trainer(tree.simulator, [Role("both", [0, 1], method)], on_round=[])
    trainer.fit(10)
    assert tree.nash_conv(tree.strategy(trainer.agents())) < 0.4  # uniform play: 0.92


def test_mirror_descent_learns_a_dominant_action():
    space = Discrete(3)
    game = OneShotGame(1, space, lambda a: a[..., 0].float())
    method = OnlineMirrorDescent(
        temperature=1.0, space=space, model_fn=lambda: MLP(1, 3, 16),
        estimator=Rollout(share=1.0), games=64, steps=100,
    )
    Trainer(game, [Role("one", [0], method)], on_round=[]).fit(4)
    policy = method.result().policy(torch.ones(1, 1), torch.ones(1, 3, dtype=torch.bool), None)[0]
    # The sum of four rounds of regrets differs by 4 between neighbours: softmax(4 * [0, 1, 2]).
    assert torch.allclose(policy, torch.softmax(4 * torch.arange(3.0), 0)[None], atol=0.02)
