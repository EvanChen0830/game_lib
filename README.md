# game_lib

One environment interface for counterfactual regret minimisation (CFR) and multi-agent reinforcement learning. It works for any multi-player game. Rules can be written in PyTorch or C++; training, evaluation and rendering are in Python.

```bash
uv sync
uv run python examples/kuhn_cfr.py       # solves Kuhn poker exactly, also with a CFR variant made of lambdas
uv run python examples/sampled_cfr.py    # MCCFR, Deep CFR, DREAM and ESCHER on Kuhn poker
uv run python examples/fishery.py        # CFR and PPO learn in one shared fishery; one lambda changes what they want
uv run python examples/league.py         # a league of opponents, a schedule, evaluation, checkpoints
uv run pytest
```

`Instruction.md` specifies every interface, shape and class; `skills/game-lib/SKILL.md` is a short guide for coding agents.

## Why CFR and RL can share it

- **A state is data, not an object.** `simulator.step(state, action)` returns a new state; the simulator itself remembers no game. CFR has to return to a decision and try every action there, which is `state[rows]`. RL simply keeps stepping.
- **Random numbers belong to the game.** Each one depends only on `(seed, clock, purpose, position)`, so all branches of a decision meet the same luck and differ only by the action. C++ produces the same numbers as Python.
- **A learning rule has two steps:** `collect` (play and measure) and `update` (learn). CFR and PPO differ only inside these two, so both can learn in the same game at the same time.

## Structure

| Folder | Contents | Subclass this to change it |
|---|---|---|
| `core/` | All interfaces, `State`, `Discrete`/`Box`, `Arena` (lets agents play) | |
| `simulator/` | `KuhnPoker` `LeducPoker` `OneShotGame` `Pursuit` `Fishery` `NativeSimulator` (C++) | `BaseSimulator`, `BaseTreeSimulator` |
| `model/` | `MLP` `EventPoolModel` `TwoHotModel` (for targets with rare huge values) | `BaseModel` |
| `agent/` | `RuleAgent` `UniformAgent` `NetworkAgent` `TabularAgent` `MixtureAgent` `ExploringAgent` | `BaseAgent` |
| `cfr/` | Regret minimisation, exact, with tables and with networks; see the next section | `BaseMethod`, `BaseEstimator`, `BaseValue` |
| `marl/` | `PPO` `MAPPO` | `BaseMethod` |
| `trainer/` | `Trainer` `Role` `Frozen` `LeagueTrainer` | `BaseTrainer` |
| `storage/` | `AppendStorage` `RingStorage` `ReservoirStorage`; `RunFolder` (config, log, checkpoints) | `BaseStorage` |
| `evaluator/` | `PayoffEvaluator` `NashConvEvaluator` `CCEEvaluator` `BestResponseEvaluator` `ProgressEvaluator` `CrossPlayEvaluator` | `BaseEvaluator` |
| `render/` | `record` `TextRenderer` `HtmlRenderer` | `BaseRenderer` |

Tensors have the same shapes everywhere, for `N` games and `P` seats: observations `[N, P, D]`, actions `[N, P, dims]`, rewards `[N, P]`.

## The CFR family

| Game | Method |
|---|---|
| Small enough to write out (`GameTree`) | `TabularCFR` `CFRPlus` `LinearCFR` `DiscountedCFR` `PredictiveCFRPlus` `DiscountedCFRPlus` `PredictiveDiscountedCFRPlus` |
| A table of the situations that come up fits | `MonteCarloCFR` (MCCFR; VR-MCCFR with a `TabularValue` baseline) |
| Too many situations for a table | `DeepCFR` (averages by keeping all versions, or with `policy_fn` by a second network), `OnlineMirrorDescent` |
| The same, each game played only once | `DREAM`, `ESCHER`, `DeepDiscountedCFRPlus` (VR-DeepDCFR+, and VR-DeepPDCFR+ with `predictive=True`) |

The sampling methods get their regrets from an estimator, and any estimator goes with any of them:

| Estimator | What it does |
|---|---|
| `ExternalSampling()` | Tries all options at every decision of the learner. Little noise, but the cost multiplies with every decision |
| `OutcomeSampling(0.6)` | Plays each game once. Cheap and noisy |
| `OutcomeSampling(0.6, baseline)` | The same with a learned value (`TabularValue`, `NetworkValue`) that takes noise out and adds no bias |
| `ValueSampling(value)` | Reads regrets off a learned value. Low noise, but only as right as the value |
| `Rollout(share=0.2, horizon=50)` | Tries all options at a few decisions and plays on for a while. For long games |

All of them are tested against exact regrets; those of `ValueSampling` are right up to the error of its value.

## Write a game

Four methods: deal, play a step, what is seen, and whether it is over.

```python
import torch
from game_lib.core import BaseSimulator, Discrete, State


class Nim(BaseSimulator):
    """Two players take 1 to 3 sticks in turn; whoever takes the last one wins."""

    num_players = 2
    action_space = Discrete(3)
    observation_size = 1

    def initial(self, draw):
        sticks = 5 + (draw(1)[:, 0] * 10).long()          # draw(k): [N, k] numbers in [0, 1)
        return State(sticks=sticks, turn=torch.zeros_like(sticks))

    def transition(self, state, action, draw):
        taken = action[..., 0].gather(1, state.turn[:, None])[:, 0] + 1
        sticks = state.sticks - taken
        won = (sticks == 0).float()
        sign = 1.0 - 2.0 * state.turn
        reward = torch.stack([won * sign, -won * sign], -1)
        return state.replace(sticks=sticks, turn=1 - state.turn), reward

    def observe(self, state):
        return state.sticks[:, None, None].expand(-1, 2, 1).float()

    def done(self, state):
        return state.sticks == 0

    # Optional: leave these two out if every seat moves at once and may do anything.
    def active(self, state):                              # whose turn it is
        return state.turn[:, None] == torch.arange(2, device=state.device)

    def legal(self, state):                               # which options are allowed
        options = torch.arange(1, 4, device=state.device)
        return (options <= state.sticks[:, None])[:, None].expand(-1, 2, -1)
```

- A game with a single simultaneous move is one line: `OneShotGame(2, Discrete(3), lambda action: ...)`.
- Several choices at once, such as moving and signalling: `Discrete(move=5, signal=3)`; each is learned on its own. Continuous actions: `Box(low, high)` (RL only).
- For a small game whose luck can be listed, subclass `BaseTreeSimulator`; `GameTree` then gives exact solutions and NashConv.

## Let players learn by different methods

```python
from game_lib.cfr import DeepCFR, Rollout
from game_lib.marl import PPO
from game_lib.model import MLP
from game_lib.trainer import Role, Trainer

game = Nim()
cfr = DeepCFR(game.action_space, lambda: MLP(1, 3, 64), Rollout(share=0.5), games=256, steps=100)
ppo = PPO(game.action_space, lambda: MLP(1, 3, 64), lambda: MLP(1, 1, 64), games=256)

trainer = Trainer(
    game,
    [
        Role("cfr", [0], cfr),
        Role("ppo", [1], ppo, utility=lambda reward, before, after: 2 * reward),
    ],
    schedule=lambda t: ["cfr", "ppo"] if t % 2 else ["ppo"],
)
trainer.fit(4)
agents = trainer.agents()   # the average policy of CFR, the newest policy of PPO
```

Utility belongs to a `Role`, not to the game: `(reward, before, after) -> [N, P]`, where `before` and `after` are the states around the step.

## Lambda or subclass

Pass a lambda for a small rule, subclass to change behaviour. `schedule` and `opponent` of `Trainer` accept both.

```python
from game_lib.agent import RuleAgent
from game_lib.cfr import GameTree, TabularCFR
from game_lib.simulator import KuhnPoker

tree = GameTree(KuhnPoker())
mine = TabularCFR(
    tree,
    accumulate=lambda total, new, t: (total + new).clamp(min=0),  # how regrets add up
    weight=lambda t: t**2,                                        # weight of a round in the average policy
)
always_first = RuleAgent(lambda observation, legal: torch.eye(3)[torch.zeros(len(legal)).long()])


class Softmax(DeepCFR):
    """Replaces how regrets become a policy, and nothing else."""

    def head(self, version):
        return lambda outputs, legal: self.space.distribution(outputs * version, legal)


class AgainstTheAverage(Trainer):
    """While one role learns, the others play their average policy."""

    def opponent(self, learner, role):
        return role.method.result()
```

For a learning rule of your own, subclass `BaseMethod`: `collect`, `update`, `acting`, and the two methods that save and restore it.

## Write the rules in C++

Write a plain-data struct and end the file with `GAME_LIB_EXPORT(MyGame)`. `game_lib/native/kuhn.cpp` is a complete example of about 40 lines; the top of `game_lib/native/game.hpp` lists the functions to implement.

```python
from game_lib.simulator import NativeSimulator
from game_lib.simulator.native import HEADERS

game = NativeSimulator(HEADERS / "kuhn.cpp")   # compiled on first use, then cached
```

From then on it is used like a game written in Python. C++ games change their state in place (`in_place = True`) and are copied only while the old state is still needed.

## Measure, save, look at a game

```python
from pathlib import Path
from game_lib.evaluator import BestResponseEvaluator, PayoffEvaluator, ProgressEvaluator
from game_lib.render import HtmlRenderer, record
from game_lib.storage import RunFolder

nim = Nim()
trainer = Trainer(
    nim, [Role("both", [0, 1], cfr)],
    evaluators=[
        PayoffEvaluator(1000),
        ProgressEvaluator([0, 1]),                   # newest policy against that of the last round
        BestResponseEvaluator([lambda: PPO(          # what a newcomer could gain
            nim.action_space, lambda: MLP(1, 3, 64), lambda: MLP(1, 1, 64), games=256
        )], seats=[0], rounds=5),
    ],
    folder=RunFolder("runs/nim", best="payoff_0"),   # config.json, metrics.jsonl, last.pt, best.pt
    on_round=[lambda t, metrics: print(t, metrics["payoff_0"])],
)
trainer.fit(6, resume=True)

frames = record(trainer.arena, trainer.agents(), seed=0)
page = HtmlRenderer(lambda frame: f"<h1>{'|' * int(frame.state.sticks[0])}</h1>").show(frames)
Path("runs/nim.html").write_text(page)
```

How far from equilibrium?

- Small games: `NashConvEvaluator`. With more than two players, or payoffs that do not add up to zero, CFR need not find a Nash equilibrium; what shrinks is the distance of all rounds together from a coarse correlated equilibrium, `CCEEvaluator`.
- Large games: `BestResponseEvaluator` trains newcomers against the frozen others and reports how much more the best one earns, for either kind of equilibrium (`play="average"` or `play="together"`). That is a lower bound.
- `CrossPlayEvaluator` puts trained agents among others they never met, such as those of another run.

## Limits

- Every step returns to Python. Rules in C++ make the rules faster, but few games with many steps stay slow. If that matters, write a `BaseEstimator` that plays whole branches in C++.
- For games with large states, lower `Rollout(chunk=...)`; otherwise all branches are in memory at once.
- Whether an option is allowed cannot depend on another choice made in the same step.
- Regrets and NashConv of `GameTree` use the reward of the game, not the utility of a `Role`.
- `CCEEvaluator` needs methods that keep the policy of every round: `DeepCFR` and its subclasses.
- `DREAM`, `ESCHER` and the baselines describe a history by `simulator.privileged(state)`. By default that is what all players see; override it if a game hides something from everybody.
- Mean-field games are not supported: rewards and transitions cannot depend on the distribution of a population. Many seats that share one `Role` are the closest thing.
- Not included: average-strategy sampling, magnetic mirror descent, PSRO, subgame solving.
- Agents may have memory (`begin`, `memory`), but no recurrent network is included; the networks of `PPO` and `DeepCFR` see only the current observation.
- States of C++ games live on the CPU. Games written in PyTorch can run on the GPU (`Trainer(..., device="cuda")`).
