"""Random numbers, states, action spaces and storage."""

import pytest
import torch

from game_lib.core import Box, Discrete, State
from game_lib.core.random import GAME, Draw, derive, pick, stream
from game_lib.storage import AppendStorage, ReservoirStorage, RingStorage, RunFolder


def numbers(count, name=GAME, clock=0):
    seed = torch.arange(count)
    return stream(seed, torch.full((count,), clock), name)


def test_random_numbers_are_uniform_and_independent():
    drawn = numbers(200_000)(3)
    assert drawn.min() >= 0
    assert drawn.max() < 1
    assert torch.allclose(drawn.mean(0), torch.tensor(0.5), atol=3e-3)
    assert torch.allclose(drawn.var(0), torch.tensor(1 / 12), atol=1e-3)
    others = [numbers(200_000, name=2)(1), numbers(200_000, clock=1)(1)]
    table = torch.corrcoef(torch.cat([drawn, *others], 1).T) - torch.eye(5)
    assert table.abs().max() < 0.01


def test_a_draw_does_not_depend_on_how_it_is_split_or_on_other_games():
    whole, split = numbers(10)(4), numbers(10)
    assert torch.equal(whole, torch.cat([split(1), split(3)], 1))
    assert torch.equal(whole[7:], Draw(numbers(10).key[7:])(4))


def test_derived_seeds_differ():
    seeds = {derive(0, a, b) for a in range(30) for b in range(30)}
    assert len(seeds) == 900


def test_pick_follows_the_chances_and_never_takes_an_impossible_option():
    chances = torch.tensor([0.0, 0.1, 0.0, 0.2, 0.0]).expand(100_000, -1)
    drawn = pick(chances, numbers(100_000)()[:, 0])
    share = torch.bincount(drawn, minlength=5) / 100_000
    assert torch.allclose(share, torch.tensor([0, 1 / 3, 0, 2 / 3, 0]), atol=5e-3)
    assert pick(chances[:1], torch.tensor([1.0])).item() == 3
    assert pick(chances[:1], torch.tensor([0.0])).item() == 1


def test_state_rows_are_copies():
    state = State(x=torch.arange(4.0), inner=State(y=torch.arange(8).view(4, 2)))
    copy = state[torch.tensor([1, 1, 3])]
    copy.x[0] = -1
    copy.inner.y[0] = -1
    assert state.x.tolist() == [0, 1, 2, 3]
    assert state.inner.y[1].tolist() == [2, 3]
    back = state.put(torch.tensor([0]), copy[torch.tensor([0])])
    assert back.x.tolist() == [-1, 1, 2, 3]
    assert back.inner.y[0].tolist() == [-1, -1]
    assert len(State.cat([state, copy])) == 7
    assert state.repeat(2).x.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    with pytest.raises(AttributeError, match="this state has x, inner"):
        _ = state.z


def test_discrete_heads_are_independent():
    space = Discrete(move=3, signal=2)
    legal = torch.tensor([[True, False, True, True, True]])
    policy = space.distribution(torch.zeros(1, 5), legal)
    assert torch.allclose(policy, torch.tensor([[0.5, 0, 0.5, 0.5, 0.5]]))
    action = torch.tensor([[2, 1]])
    assert torch.allclose(space.log_prob(policy, action).exp(), torch.tensor([0.25]))
    assert torch.allclose(space.entropy(policy), torch.tensor([2 * torch.tensor(2.0).log()]))
    greedy = space.greedy(torch.tensor([[1.0, 9, 2, 5, 3]]), legal)
    assert greedy.tolist() == [[0, 0, 1, 1, 0]]
    rows, options, actions = space.alternatives(action, legal)
    assert rows.tolist() == [0, 0, 0, 0]
    assert options.tolist() == [0, 2, 3, 4]
    assert actions.tolist() == [[0, 1], [2, 1], [2, 0], [2, 1]]


def test_box_samples_what_it_says():
    space = Box(-2, 6, dims=2)
    legal = torch.ones(1, 4, dtype=torch.bool)
    policy = space.distribution(torch.tensor([[0.5, 0, 0.7, 0.0]]), legal)
    drawn = space.sample(policy.expand(100_000, -1), numbers(100_000)(2))
    mean, spread = policy[0, :2], policy[0, 2:].exp()
    assert mean.tolist() == [4, 2]
    assert torch.allclose(drawn.mean(0), mean, atol=0.05)
    assert torch.allclose(drawn.std(0), spread, rtol=0.02)
    average = -space.log_prob(policy.expand(100_000, -1), drawn).mean()
    assert torch.allclose(average, space.entropy(policy)[0], atol=0.02)


def fill(storage, batches=10, rows=100):
    generator = torch.Generator().manual_seed(0)
    for number in range(batches):
        start = number * rows
        storage.add({"x": torch.arange(start, start + rows).float()}, generator)
    return storage


def test_append_storage_keeps_everything():
    storage = fill(AppendStorage(dtypes={"x": torch.half}))
    assert len(storage) == 1000
    assert storage.take(torch.arange(1000))["x"].tolist() == list(range(1000))
    seen = torch.cat([b["x"] for b in storage.batches(64, torch.Generator())])
    assert sorted(seen.tolist()) == list(range(1000))


def test_ring_storage_keeps_the_newest():
    storage = fill(RingStorage(150))
    assert sorted(storage.take(torch.arange(150))["x"].tolist()) == list(range(850, 1000))
    storage = fill(RingStorage(30))  # one batch is larger than the ring
    assert sorted(storage.take(torch.arange(30))["x"].tolist()) == list(range(970, 1000))


def test_reservoir_storage_keeps_old_and_new_alike():
    counts = torch.zeros(10)
    for seed in range(300):
        storage, generator = ReservoirStorage(50), torch.Generator().manual_seed(seed)
        for number in range(10):
            storage.add({"batch": torch.full((40,), number)}, generator)
        assert len(storage) == 50
        counts += torch.bincount(storage.take(torch.arange(50))["batch"], minlength=10)
    expected = 300 * 50 / 10
    assert (counts - expected).abs().max() < 4 * (expected * 0.9) ** 0.5


def test_storage_state_can_be_restored():
    first, second = fill(ReservoirStorage(50), 3), ReservoirStorage(50)
    second.load_state_dict(first.state_dict())
    for storage in (first, second):
        storage.add({"x": -torch.arange(500.0)}, torch.Generator().manual_seed(9))
    assert torch.equal(first.columns["x"], second.columns["x"])


def test_run_folder_keeps_the_best(tmp_path):
    folder = RunFolder(tmp_path / "run", {"note": 1}, best="gap")
    for number, gap in enumerate([3.0, 1.0, 2.0]):
        folder.log(number, {"gap": gap})
        folder.save({"number": number}, {"gap": gap})
    folder.save({"number": 3}, {})  # a round without evaluation
    assert folder.load("best") == {"number": 1}
    assert folder.load("last") == {"number": 3}
    assert [row["gap"] for row in folder.metrics()] == [3.0, 1.0, 2.0]


def test_keep_equals_indexing_and_refuses_to_lose_games():
    def fresh():
        return State(a=torch.arange(6), inner=State(b=torch.arange(12).view(6, 2)))

    order = torch.tensor([0, 5, 2, 4])  # games 1 and 3 left, the last two take their places
    kept, copied = fresh().keep_(order), fresh()[order]
    assert torch.equal(kept.a, copied.a)
    assert torch.equal(kept.inner.b, copied.inner.b)
    with pytest.raises(ValueError, match="cut off"):
        fresh().keep_(torch.tensor([1, 0, 2, 3]))
