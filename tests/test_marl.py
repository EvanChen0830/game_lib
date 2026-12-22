"""PPO: advantages against a loop, learning against known solutions."""

import torch

from game_lib.agent import UniformAgent
from game_lib.core import Arena, Box, Discrete
from game_lib.evaluator import PayoffEvaluator
from game_lib.marl import MAPPO, PPO
from game_lib.model import MLP
from game_lib.simulator import Fishery, KuhnPoker, OneShotGame, Pursuit
from game_lib.trainer import Frozen, Role, Trainer


def make(game, **settings):
    seen, space = game.observation_size, game.action_space
    return PPO(space, lambda: MLP(seen, space.size, 32), lambda: MLP(seen, 1, 32), **settings)


def by_hand(turns, seat, game, value, discount, smoothing):
    """Advantages of one game, by the definition and one decision at a time."""
    decisions, income = [], []
    for turn in turns:
        row = (turn.rows == game).nonzero()[:, 0]
        if not len(row):
            break
        if turn.decision.active[row, seat]:
            decisions.append(value(turn.decision.observation[row, seat]))
            income.append(0.0)
        if income:
            income[-1] += float(turn.reward[row, seat])
        last = (turn, row)
    turn, row = last
    rest = 0.0
    if not turn.done[row]:
        simulator = turn.simulator
        rest = value(simulator.observe(turn.after.state[row])[:, seat])
    values = [*decisions, rest]
    surprise = [income[i] + discount * values[i + 1] - values[i] for i in range(len(decisions))]
    return [
        sum((discount * smoothing) ** (j - i) * surprise[j] for j in range(i, len(surprise)))
        for i in range(len(surprise))
    ]


def check_advantages(game, max_steps):
    method = make(game, games=20, max_steps=max_steps, discount=0.9, smoothing=0.8)
    arena, agents = Arena(game), [UniformAgent(game.action_space)] * game.num_players
    turns = list(arena.run(arena.deal(agents, 20, seed=1), agents, max_steps))
    for turn in turns:
        turn.simulator = game
    value = lambda seen: float(method.critic(seen)[0, 0])
    for seat in range(game.num_players):
        batch, _ = method._advantages(arena, turns, seat)
        expected = [by_hand(turns, seat, g, value, 0.9, 0.8) for g in range(20)]
        flat = torch.tensor([a for game_ in expected for a in game_])
        assert torch.allclose(batch["advantage"].sort().values, flat.sort().values, atol=1e-4)


def test_advantages_when_players_take_turns():
    check_advantages(KuhnPoker(), None)


def test_advantages_when_games_are_cut():
    check_advantages(Fishery(boats=2, seasons=12), 7)


def test_ppo_finds_the_only_equilibrium():
    # Each uses x of a shared good, worth 9 - total per unit. Both use 3 in the only
    # equilibrium, although 2.25 each would be better for both.
    def worth(action):
        amount = action[..., 0].clamp(min=0)
        return amount * (9 - amount.sum(-1, keepdim=True))

    game = OneShotGame(2, Box(0, 6), worth)
    fast = lambda parameters: torch.optim.Adam(parameters, 3e-3)
    methods = [make(game, games=2048, entropy=0.0, optimizer_fn=fast, seed=s) for s in (0, 1)]
    roles = [Role(str(seat), [seat], method) for seat, method in enumerate(methods)]
    Trainer(game, roles, on_round=[]).fit(60)
    legal = torch.ones(2, 2, dtype=torch.bool)
    for seat, method in enumerate(methods):
        policy, _ = method.acting().policy(torch.eye(2), legal, None)
        assert abs(float(policy[seat, 0]) - 3) < 0.25


def test_hunters_learn_together():
    game = Pursuit()
    space, runner = game.action_space, UniformAgent(game.action_space)
    before = PayoffEvaluator().evaluate(Arena(game), [runner] * 3, seed=0)["payoff_0"]
    method = MAPPO(
        space, lambda: MLP(game.observation_size, space.size),
        lambda: MLP(MAPPO.critic_size(game), 1), games=512,
    )
    roles = [Role("hunters", [0, 1], method), Role("runner", [2], Frozen(runner))]
    trainer = Trainer(game, roles, evaluators=[PayoffEvaluator()], evaluate_every=12, on_round=[])
    after = trainer.fit(12)["payoff_0"]
    assert before < 0.5
    assert after > 0.8


def test_the_critic_may_see_more_than_the_policy():
    game = Fishery(boats=2, seasons=5, capacity=300.0)  # so many that no game ends early
    seen = MAPPO.critic_size(game)
    assert seen == game.privileged(game.reset(1, 0)).shape[1] + 2
    method = MAPPO(
        game.action_space, lambda: MLP(2, game.action_space.size), lambda: MLP(seen, 1), games=8
    )
    agents = [method.acting()] * 2
    batch, _ = method.collect(Arena(game), agents, [0, 1], seed=0)
    assert batch["critic_input"].shape == (8 * 5 * 2, seen)
    assert batch["observation"].shape == (8 * 5 * 2, 2)


def test_two_options_with_known_payoffs():
    game = OneShotGame(1, Discrete(2), lambda a: a[..., 0].float())
    method = make(game, games=256, entropy=0.0)
    Trainer(game, [Role("one", [0], method)], on_round=[]).fit(60)
    policy, _ = method.acting().policy(torch.ones(1, 1), torch.ones(1, 2, dtype=torch.bool), None)
    assert policy[0, 1] > 0.9
