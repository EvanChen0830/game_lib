"""The rules of the built-in games."""

import itertools

import pytest
import torch

from game_lib.agent import UniformAgent
from game_lib.cfr import Rollout
from game_lib.core import Arena, Discrete
from game_lib.simulator import (
    Fishery,
    KuhnPoker,
    LeducPoker,
    NativeSimulator,
    OneShotGame,
    Pursuit,
)
from game_lib.simulator.native import HEADERS

GAMES = {
    "kuhn": KuhnPoker,
    "leduc": LeducPoker,
    "fishery": Fishery,
    "pursuit": Pursuit,
    "one_shot": lambda: OneShotGame(3, Discrete(4), lambda a: a[..., 0].float()),
    "native": lambda: NativeSimulator(HEADERS / "kuhn.cpp"),
}


@pytest.mark.parametrize("name", GAMES)
def test_every_game_keeps_the_contract(name):
    game = GAMES[name]()
    agents = [UniformAgent(game.action_space)] * game.num_players
    arena = Arena(game)
    turns = list(arena.run(arena.deal(agents, 200, seed=1), agents))
    players, space = game.num_players, game.action_space
    for turn in turns:
        count, decision = len(turn.rows), turn.decision
        assert decision.observation.shape == (count, players, game.observation_size)
        assert decision.legal.shape == (count, players, space.size)
        assert turn.reward.shape == (count, players)
        assert decision.active.any(-1).all()
        chosen = decision.legal.gather(-1, space.flat(decision.action))
        assert chosen[decision.active].all()
        # The step did not touch the games it started from.
        again, reward = game.step(turn.before.state, decision.action)
        assert torch.equal(reward, game.step(turn.before.state, decision.action)[1])
        assert torch.equal(game.observe(again), game.observe(turn.after.state))
    assert turns[-1].done.all()


@pytest.mark.parametrize("name", GAMES)
def test_a_game_does_not_depend_on_its_batch(name):
    game = GAMES[name]()
    agents = [UniformAgent(game.action_space)] * game.num_players
    arena = Arena(game)
    table = arena.deal(agents, 50, seed=2)
    rows = torch.tensor([3, 41])
    whole, part = torch.zeros(50, game.num_players), torch.zeros(2, game.num_players)
    for turn in arena.run(table, agents):
        whole[turn.rows] += turn.reward
    for turn in arena.run(table[rows], agents):
        part[turn.rows] += turn.reward
    assert torch.equal(whole[rows], part)


def test_kuhn_pays_by_the_rules():
    # Written independently: who wins and how much, for every deal and line of play.
    game = KuhnPoker()
    for deal, line in itertools.product(range(6), ["pp", "pbp", "pbb", "bp", "bb"]):
        cards = list(itertools.permutations(range(3), 2))[deal]
        higher = 1 if cards[0] > cards[1] else -1
        expected = {"pp": higher, "pbp": -1, "pbb": 2 * higher, "bp": 1, "bb": 2 * higher}[line]
        state = game.apply_chance(game.root(1, "cpu"), torch.tensor([deal]))
        for number, move in enumerate(line):
            assert not game.done(state)
            assert game.active(state)[0].tolist() == [number % 2 == 0, number % 2 == 1]
            action = torch.full((1, 2, 1), "pb".index(move))
            state, reward = game.apply(state, action)
        assert game.done(state)
        assert reward[0].tolist() == [expected, -expected]


def test_kuhn_in_cpp_plays_the_same_games():
    python, native = KuhnPoker(), NativeSimulator(HEADERS / "kuhn.cpp")
    agents = [UniformAgent(python.action_space)] * 2
    results = []
    for game in (python, native):
        arena = Arena(game)
        turns = list(arena.run(arena.deal(agents, 5000, seed=3), agents))
        results.append([(t.rows, t.decision.observation, t.reward) for t in turns])
    for ours, theirs in zip(*results, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(ours, theirs, strict=True))


def test_pursuit_wraps_and_ends_when_caught():
    game = Pursuit(hunters=1, size=5, length=3)
    state = game.reset(1, 0).replace(place=torch.tensor([[[0, 0], [4, 0]]]))
    stay, up = 0, 4  # up: one row less, from row 0 to row 4
    after, reward = game.step(state, torch.tensor([[[up], [stay]]]))
    assert after.place[0, 0].tolist() == [4, 0]
    assert reward.tolist() == [[1, -1]]
    assert game.done(after).item()


def test_fishery_shares_the_catch_and_regrows():
    game = Fishery(boats=2, seasons=6, capacity=30.0)
    arena, agents = Arena(game), [UniformAgent(game.action_space)] * 2
    for turn in arena.run(arena.deal(agents, 500, seed=4), agents):
        fish, effort = turn.before.state.fish, turn.decision.action[..., 0].float()
        enough = effort.sum(1) <= fish
        assert torch.allclose(turn.reward[enough], effort[enough])
        assert torch.allclose(turn.reward[~enough].sum(1), fish[~enough])
        left = fish - turn.reward.sum(1)
        growth = turn.after.state.fish - left
        full = left * (1 - left / 30)
        assert (growth >= 0.4 * full - 1e-4).all()
        assert (growth <= 0.8 * full + 1e-4).all()


def test_stepping_in_place_gives_the_same_games():
    """Games that are overwritten and moved around end exactly like copied ones."""
    class Copying(NativeSimulator):
        in_place = False

        def transition(self, state, action, draw):
            return super().transition(state.clone(), action, draw)

    results = []
    for kind in (NativeSimulator, Copying):
        game = kind(HEADERS / "kuhn.cpp")
        arena, agents = Arena(game), [UniformAgent(game.action_space)] * 2
        rollout = Rollout(share=1.0, until=lambda now, start: now.clock > start.clock + 1)
        batch, _ = rollout.estimate(arena, agents, 0, 300, seed=2)
        results.append((arena.play(agents, 300, seed=1), batch["regret"], batch["observation"]))
    for ours, theirs in zip(*results, strict=True):
        assert torch.equal(ours, theirs)


def test_a_step_leaves_the_old_state_alone():
    game = NativeSimulator(HEADERS / "kuhn.cpp")
    state = game.reset(10, seed=1)
    before = state.raw.clone()
    game.step(state, torch.ones(10, 2, 1, dtype=torch.long))
    assert torch.equal(state.raw, before)
