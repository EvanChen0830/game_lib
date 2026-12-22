"""The loop: roles, opponents, utilities, checkpoints, measurements, pictures."""

import pytest
import torch

from game_lib.agent import MixtureAgent, UniformAgent
from game_lib.cfr import CFRPlus, DeepCFR, ExternalSampling, GameTree, Rollout
from game_lib.core import Arena
from game_lib.evaluator import BestResponseEvaluator, NashConvEvaluator, PayoffEvaluator
from game_lib.marl import PPO
from game_lib.model import MLP, EventPoolModel
from game_lib.render import HtmlRenderer, TextRenderer, record
from game_lib.simulator import Fishery, KuhnPoker
from game_lib.storage import ReservoirStorage, RunFolder
from game_lib.trainer import Frozen, LeagueTrainer, Role, Trainer

GAME = KuhnPoker()
SPACE = GAME.action_space


def ppo(**settings):
    return PPO(SPACE, lambda: MLP(11, 2, 16), lambda: MLP(11, 1, 16), games=128, **settings)


def deep():
    return DeepCFR(
        SPACE, lambda: MLP(11, 2, 16), ExternalSampling(), games=128, steps=20,
        storage=ReservoirStorage(300),
    )


def both():
    return [Role("cfr", [0], deep()), Role("ppo", [1], ppo())]


def test_cfr_and_ppo_learn_in_one_game():
    metrics = Trainer(GAME, both(), on_round=[]).fit(2)
    assert {"cfr/loss", "cfr/samples", "ppo/critic_loss", "ppo/utility"} <= set(metrics)


def test_a_resumed_run_equals_an_unbroken_one(tmp_path):
    tree = GameTree(GAME)
    whole = Trainer(GAME, both(), on_round=[])
    whole.fit(4)
    Trainer(GAME, both(), folder=RunFolder(tmp_path / "run"), on_round=[]).fit(2)
    second = Trainer(GAME, both(), folder=RunFolder(tmp_path / "run"), on_round=[])
    second.fit(4, resume=True)
    assert torch.equal(tree.strategy(whole.agents()), tree.strategy(second.agents()))
    assert [row["round"] for row in second.folder.metrics()] == [1, 2, 3, 4]
    with pytest.raises(FileExistsError):
        Trainer(GAME, both(), folder=RunFolder(tmp_path / "run"), on_round=[]).fit(5)


def test_schedule_and_opponent_can_be_lambdas():
    met = []
    uniform = UniformAgent(SPACE)
    trainer = Trainer(
        GAME, both(), on_round=[],
        schedule=lambda t: ["cfr"] if t % 2 else ["ppo"],
        opponent=lambda learner, role: met.append((learner, role.name)) or uniform,
    )
    assert "ppo/utility" not in trainer.fit(1)
    assert "cfr/loss" not in trainer.fit(2)
    assert met == [("cfr", "ppo"), ("ppo", "cfr")]


def test_league_mixes_newest_average_and_reference():
    reference = UniformAgent(SPACE)
    trainer = LeagueTrainer(GAME, both(), reference=reference, on_round=[])
    trainer.fit(2)
    opponent = trainer.opponent("ppo", trainer.roles["cfr"])
    assert isinstance(opponent, MixtureAgent)
    assert opponent.members[2] is reference
    assert sum(share for share, _ in opponent.components()) == pytest.approx(1)


def test_every_seat_needs_one_role():
    with pytest.raises(ValueError, match="exactly one role"):
        Trainer(GAME, [Role("a", [0], ppo())])


def test_utility_belongs_to_a_role():
    game = Fishery(boats=2)
    uniform = UniformAgent(game.action_space)
    keeper = lambda reward, before, after: reward + 0.1 * after.fish[:, None]
    plain, other = Arena(game), Arena(game, {1: keeper})
    agents = [uniform, uniform]
    first, second = (arena.play(agents, 100, seed=3) for arena in (plain, other))
    assert torch.equal(first[:, 0], second[:, 0])
    bonus = torch.zeros(100, dtype=torch.float64)
    for turn in plain.run(plain.deal(agents, 100, seed=3), agents):
        bonus[turn.rows] += 0.1 * turn.after.state.fish
    assert torch.allclose(second[:, 1] - first[:, 1], bonus, atol=1e-3)


def test_utility_changes_what_is_learned():
    game = Fishery(boats=3)

    def catch(utility):
        method = DeepCFR(
            game.action_space, lambda: MLP(2, 5, 32), Rollout(share=0.2), games=128, steps=100
        )
        trainer = Trainer(game, [Role("boats", [0, 1, 2], method, utility)], on_round=[])
        trainer.fit(6)
        return float(Arena(game).play(trainer.agents(), 1000, seed=1).sum(1).mean())

    selfish = catch(None)
    shared = catch(lambda reward, before, after: reward.sum(1, keepdim=True).expand_as(reward))
    assert shared > 1.5 * selfish


def test_learned_best_response_finds_most_of_the_exact_gain():
    tree = GameTree(GAME)
    agents = [UniformAgent(SPACE)] * 2
    exact = tree.best_response(tree.uniform(), 0) - float(tree.values(tree.uniform())[0])
    evaluator = BestResponseEvaluator(
        [lambda: ppo(entropy=0.0, optimizer_fn=lambda p: torch.optim.Adam(p, 1e-2))],
        seats=[0], rounds=40, games=20_000,
    )
    found = evaluator.evaluate(Arena(GAME), agents, seed=0)
    assert 0.8 * exact < found["gain_0"] < exact + 4 * found["gain_0_se"]


def test_payoffs_agree_with_the_exact_value():
    tree = GameTree(GAME)
    found = PayoffEvaluator(50_000).evaluate(Arena(GAME), [UniformAgent(SPACE)] * 2, seed=1)
    exact = float(tree.values(tree.uniform())[0])
    assert abs(found["payoff_0"] - exact) < 4 * found["payoff_0_se"]


def test_evaluators_and_best_checkpoint(tmp_path):
    tree = GameTree(GAME)
    roles = [Role("both", [0, 1], CFRPlus(tree))]
    folder = RunFolder(tmp_path / "run", best="nash_conv")
    trainer = Trainer(
        GAME, roles, evaluators=[NashConvEvaluator(tree)], evaluate_every=5, folder=folder,
        on_round=[], early_stop_fn=lambda m: m.get("nash_conv", 1) < 0.1,
    )
    assert trainer.fit(500)["nash_conv"] < 0.1
    assert trainer.round < 500
    scores = [row["nash_conv"] for row in folder.metrics() if "nash_conv" in row]
    again = Trainer(GAME, [Role("both", [0, 1], CFRPlus(tree))], on_round=[])
    again.load_state_dict(folder.load("best"))
    assert tree.nash_conv(tree.strategy(again.agents())) == pytest.approx(min(scores), abs=1e-6)


def test_recording_and_pictures():
    agents = [UniformAgent(SPACE)] * 2
    frames = record(Arena(GAME), agents, seed=5)
    assert frames[-1].decision is None
    assert torch.equal(frames[-1].total, sum(frame.reward for frame in frames))
    draw = lambda frame: f"<b>{frame.state.card[0].tolist()}</b></script>"
    text = TextRenderer(draw).show(frames)
    assert text.count("step ") == len(frames)
    page = HtmlRenderer(draw).show(frames)
    assert "/*MOMENTS*/" not in page
    assert page.count("</script>") == 1  # pictures cannot end the script


def test_event_pool_reads_the_history():
    model = EventPoolModel(inputs=30, outputs=4, start=5, events=6, features=3)
    seen = torch.randn(50, 30)
    model.prepare(seen)
    assert torch.equal(model.spread[5:8], model.spread[8:11])
    answer = model(seen)
    assert answer.shape == (50, 4)
    changed = seen.clone()
    changed[:, 5:8] += 1  # the newest event
    assert not torch.allclose(model(changed), answer)


def test_frozen_roles_do_not_learn():
    trainer = Trainer(
        GAME, [Role("a", [0], ppo()), Role("b", [1], Frozen(UniformAgent(SPACE)))], on_round=[]
    )
    assert trainer.schedule(1) == ["a"]
