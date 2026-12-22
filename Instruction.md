## 1. Directory Structure

Interfaces live in `core/`; everything else is an implementation of one of them. A family of learning rules has its own folder (`cfr/`, `marl/`), and nothing outside a family depends on it, except evaluators and examples.

```text
game_lib/
├── core/
│   ├── state.py             # State: a batch of games as plain data
│   ├── random.py            # Random numbers that belong to a game
│   ├── space.py             # ActionSpace, Discrete (one or several heads), Box
│   ├── arena.py             # Arena: lets agents play; Table, Decision, Turn
│   ├── base_simulator.py    # BaseSimulator, BaseTreeSimulator
│   ├── base_agent.py        # BaseAgent
│   ├── base_model.py        # BaseModel
│   ├── base_method.py       # BaseMethod, Frozen
│   ├── base_trainer.py      # Role, BaseTrainer
│   ├── base_storage.py      # BaseStorage
│   ├── base_evaluator.py    # BaseEvaluator
│   └── base_renderer.py     # BaseRenderer
├── simulator/               # Games; native.py compiles games written in C++
├── native/                  # game.hpp (C++ interface), kuhn.cpp (example)
├── model/                   # MLP, EventPoolModel, TwoHotModel
├── agent/                   # Rule, network, table, mixture, exploring
├── cfr/
│   ├── tree.py              # GameTree: a small game written out, exact numbers
│   ├── formulas.py          # The formulas in which the variants of CFR differ
│   ├── matching.py          # Regret matching
│   ├── average.py           # Games that show a player's average strategy
│   ├── table.py             # KeyedTable: grows with the situations that come up
│   ├── fitting.py           # Fitting networks to samples
│   ├── estimator/           # How regrets are measured
│   │   ├── base.py          #   BaseEstimator
│   │   ├── external.py      #   ExternalSampling
│   │   ├── outcome.py       #   OutcomeSampling, optionally with a baseline
│   │   ├── rollout.py       #   Rollout
│   │   └── value.py         #   ValueSampling
│   ├── value/               # Values of histories: TabularValue, NetworkValue
│   └── method/              # What is learned from regrets
│       ├── tabular.py       #   TabularCFR and its named variants (exact)
│       ├── monte_carlo.py   #   MonteCarloCFR
│       ├── deep.py          #   DeepCFR
│       ├── deep_discounted.py   # DeepDiscountedCFRPlus
│       ├── model_free.py    #   DREAM, ESCHER
│       └── mirror_descent.py    # OnlineMirrorDescent
├── marl/method/             # PPO, MAPPO
├── trainer/                 # Trainer, LeagueTrainer
├── storage/                 # Append, ring, reservoir; RunFolder
├── evaluator/               # Payoffs, distances from equilibrium, comparisons
└── render/                  # Recording and showing games
```

---

## 2. The Usage Contract (Target Workflow)

This is the canonical example the library must support.

```python
from game_lib.cfr import DeepCFR, ExternalSampling, GameTree
from game_lib.evaluator import BestResponseEvaluator, NashConvEvaluator, PayoffEvaluator
from game_lib.marl import PPO
from game_lib.model import MLP
from game_lib.simulator import LeducPoker
from game_lib.storage import RunFolder
from game_lib.trainer import Role, Trainer

# 1. The game: rules only. It never holds a running game.
game = LeducPoker()
space, seen = game.action_space, game.observation_size

# 2. Learning rules. Each is made from functions that make networks, never from networks.
cfr = DeepCFR(
    space,
    model_fn=lambda: MLP(seen, space.size, 64),
    estimator=ExternalSampling(),
    games=512,
    steps=100,
)
ppo = PPO(space, lambda: MLP(seen, space.size, 64), lambda: MLP(seen, 1, 64), games=512)

# 3. Roles: who sits where, how it learns, what it wants.
roles = [
    Role("cfr", [0], cfr),
    Role("ppo", [1], ppo, utility=lambda reward, before, after: 0.5 * reward),
]

# 4. Training. Everything random follows from the seed.
trainer = Trainer(
    game,
    roles,
    seed=0,
    schedule=lambda t: ["cfr", "ppo"],
    evaluators=[
        PayoffEvaluator(games=1000),
        NashConvEvaluator(GameTree(game)),  # small games only
        BestResponseEvaluator([lambda: PPO(
            space, lambda: MLP(seen, space.size, 64), lambda: MLP(seen, 1, 64), games=512
        )], seats=[0], rounds=5),           # any game
    ],
    evaluate_every=2,
    folder=RunFolder("runs/leduc", config={"games": 512}, best="nash_conv"),
)
trainer.fit(rounds=2, resume=True)

# 5. The result: one agent per seat.
agents = trainer.agents()                    # "average"; also "newest" and "together"
payoffs = trainer.arena.play(agents, games=100, seed=1)  # [games, seats]
```

---

## 3. Data Contracts

`N` games, `P` seats, `D` numbers in an observation, `size` numbers in a policy, `dims` numbers in an action, `M` rows of any batch.

### 3.1 States

- A `State` holds named tensors whose first dimension is `N`. Indexing copies: `state[rows]` branches games.
- `simulator.step(state, action)` returns a new state. A simulator has no attributes that change.
- `state.seed` and `state.clock` are added by the simulator; a game's whole future follows from them and the actions. Copies of a game therefore share their luck until `simulator.reseed`.
- `in_place = True` allows `transition` to overwrite its argument; callers that still need the old state get a copy.

### 3.2 Shapes

| What | Shape |
|---|---|
| Observations | `[N, P, D]` |
| Active seats, bool | `[N, P]` |
| Legal options, bool | `[N, P, size]` |
| Policies | `[N, P, size]`, or `[M, size]` for one seat |
| Actions | `[N, P, dims]` |
| Rewards and utilities | `[N, P]` |
| Privileged information (training only) | `[N, any]` |

- `Discrete(5)`: `size = 5`, `dims = 1`. `Discrete(move=5, signal=3)`: `size = 8`, `dims = 2`; every head is normalised on its own.
- Entries of seats that are not active mean nothing.

### 3.3 Samples of an Estimator

A flat dictionary, one row per decision of the measured seat:

```text
{
    "observation": [M, D],
    "legal":       [M, size]  bool,
    "regret":      [M, size]  0 where illegal,
    "weight":      [M]        how much the row counts,
}
```

The sum of `weight * regret` over the rows of an information set, divided by the number of games, estimates its counterfactual regret up to a factor that is the same in every round. New estimators must be tested against `GameTree.regrets`.

### 3.4 Metrics

Plain `dict[str, float]`. Metrics of a role are logged as `ROLE/name`, those of evaluators as `name_SEAT`; a standard error has the suffix `_se`.

---

## 4. Class Specifications

### 4.1 Core (`core/`)

#### `BaseSimulator`

- **Role:** Rules of a game.
- **Must implement:** `initial(draw) -> State`, `transition(state, action, draw) -> (State, reward)`, `observe(state)`, `done(state)`; attributes `num_players`, `action_space`, `observation_size`.
- **May override:** `active` (turns), `legal` (forbidden options), `privileged` (what critics and history values see).

#### `BaseTreeSimulator(BaseSimulator)`

- **Role:** A game whose luck can be listed, so that `GameTree` can solve it.
- **Must implement:** `root`, `apply`, `observe`, `done`; with luck also `chance` and `apply_chance`. `initial` and `transition` follow from these.

#### `BaseAgent`

- **Role:** A fixed way to play.
- **Must implement:** `policy(observation, legal, memory) -> (policy, memory)`.
- **May override:** `begin(draw)` (memory at the start of a game), `components()` (mixtures).

#### `BaseModel`

- **Role:** A network that measures its own units.
- **Must implement:** `body(inputs)` on normalised inputs.
- **May override:** `loss(observation, target)` and `size_of(targets)`, together, for another kind of regression.
- `prepare(observation, target, counts, groups)` measures scales; outputs of one group share a scale.

#### `BaseMethod`

- **Role:** A learning rule.
- **Must implement:** `collect(arena, agents, seats, seed) -> (batch, metrics)`, `update(batch, seed) -> metrics`, `acting()`, `state_dict()`, `load_state_dict(state)`.
- **May override:** `result()` (the policy to use after training) and `rounds()` (all rounds, drawn together).
- A resumed run must equal an unbroken one bit by bit.

#### `BaseTrainer`

- **Role:** The loop.
- **May override:** `schedule(round)` and `opponent(learner, role)`; both can also be passed as functions.

#### `BaseStorage`, `BaseEvaluator`, `BaseRenderer`

- `places(count, generator)`: which rows are kept, and where.
- `evaluate(arena, agents, seed) -> metrics`; the attribute `play` says which policies it wants.
- `show(frames)`: what a recorded game looks like.

### 4.2 Regret Minimisation (`cfr/`)

A method is an estimator (how regrets are measured) and a memory (what is kept of them). Any estimator works with any sampling method.

| Estimator | Cost per game | Unbiased | For |
|---|---|---|---|
| `ExternalSampling` | grows with every decision of the learner | yes | few decisions |
| `Rollout` | one branch per option at some decisions | yes, times the learner's own reach | long games |
| `OutcomeSampling` | one game | yes, noisy | any game |
| `OutcomeSampling(baseline=...)` | one game and a learned value | yes, less noisy | any game |
| `ValueSampling` | one game and a learned value | only as right as the value | long games |

| Method | Memory | Published as |
|---|---|---|
| `TabularCFR` and variants | full table, exact regrets | CFR, CFR+, Linear CFR, DCFR, PCFR+, DCFR+, PDCFR+ |
| `MonteCarloCFR` | table of the situations seen | MCCFR; with `TabularValue`: VR-MCCFR |
| `DeepCFR` | network on all rounds' samples | Deep CFR (`policy_fn=...`), SD-CFR (default) |
| `DREAM` | the same, `OutcomeSampling` with `NetworkValue` | DREAM |
| `ESCHER` | the same, `ValueSampling` with `NetworkValue` | ESCHER |
| `DeepDiscountedCFRPlus` | network that learns from its last version | VR-DeepDCFR+, VR-DeepPDCFR+ (`predictive=True`) |
| `OnlineMirrorDescent` | as `DeepCFR`, softmax instead of regret matching | OMD, fitted to measured regrets; not the deep version of Lauriere et al. 2022, which learns from transitions |

- Variants differ only in `accumulate`, `weight` and `preview` (`formulas.py`): `MonteCarloCFR(space, estimator, **formulas.linear())`.
- A baseline must never have seen the games it is applied to.

### 4.3 Reinforcement Learning (`marl/`)

- `PPO`: independent learners. `MAPPO`: a critic that sees `privileged(state)`; override `critic_input` for another critic.

### 4.4 Evaluators (`evaluator/`)

| Evaluator | Returns | Needs |
|---|---|---|
| `PayoffEvaluator` | `payoff_SEAT` | |
| `NashConvEvaluator` | `nash_conv` | `GameTree` |
| `CCEEvaluator` | `cce_gap_SEAT` | `GameTree`, methods with `rounds()` |
| `BestResponseEvaluator` | `gain_SEAT`, a lower bound; with `play="together"` for the CCE gap | learners |
| `ProgressEvaluator` | `progress_SEAT` over the last evaluation | |
| `CrossPlayEvaluator` | `among_GROUP_SEAT` | other agents |
