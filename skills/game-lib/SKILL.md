---
name: game-lib
description: Build games, train agents with counterfactual regret minimisation (CFR, MCCFR, Deep CFR, DREAM, ESCHER) or multi-agent reinforcement learning (PPO, MAPPO), measure distance from equilibrium, or extend this PyTorch library. Use for any work that imports or changes the `game_lib` package.
---

# game_lib

One environment interface for regret minimisation and multi-agent reinforcement
learning. Both kinds of learner can train in the same game at the same time.

## Start with the contracts

1. Read `Instruction.md`: directory structure, the canonical example, shapes, and
   what every class must implement.
2. Open the closest implementation and the closest file in `examples/`.
3. Follow `.agent/rules/`. The strictest ones: English only, nothing about a
   particular application, no defensive code, every random number from the seed.

## Pick a learner

| Situation | Use |
|---|---|
| The whole game fits in memory | `GameTree` with `PredictiveCFRPlus`, `DiscountedCFR`, ... |
| A table of situations fits, the tree does not | `MonteCarloCFR(space, ExternalSampling())` |
| The same, with many options or decisions | `MonteCarloCFR(space, OutcomeSampling(0.6, TabularValue()))` |
| Too many situations, few decisions per seat | `DeepCFR(..., ExternalSampling())` |
| Long games | `DeepCFR(..., Rollout(share=..., horizon=...))` |
| Games that should be played only once | `DREAM`, `ESCHER`, `DeepDiscountedCFRPlus` |
| Continuous actions, or cooperation | `PPO`, `MAPPO` |

Two roles with separate methods learn in turn, which converges faster in exact
CFR than one role in both seats.

## Contracts that are easy to break

- A simulator holds rules, never a running game. `transition` returns a new state
  (or sets `in_place = True`).
- Luck comes from `draw(k)`, not from `torch.rand`.
- If one method plays several seats, the observation must say which seat it is.
- `GameTree` needs `BaseTreeSimulator`, a single head, and observations that show
  everything the player ever saw or did.
- `model_fn` makes a new network on every call: `lambda: MLP(...)`, not a network.
- `trainer.agents()` is the average policy of CFR. The newest CFR policy
  (`agents("newest")`) is usually far from equilibrium; do not judge training by it.
- With more than two players, or payoffs that do not cancel, judge CFR by
  `CCEEvaluator`, or by `BestResponseEvaluator(..., play="together")`. NashConv need
  not go to 0.
- Utilities belong to roles. `GameTree`, `NashConvEvaluator` and `CCEEvaluator` use
  the game's reward instead.

## Extend

- **Game:** subclass `BaseSimulator`; the smallest example is `OneShotGame`, one with
  turns and cards is `KuhnPoker`. In C++: copy `native/kuhn.cpp`.
- **Variant of CFR:** a dictionary of lambdas as in `cfr/formulas.py`.
- **Way to measure regrets:** subclass `BaseEstimator`; keep the meaning of `weight`.
- **Learning rule:** subclass `BaseMethod`, or `DeepCFR` and override `head`, `update`
  or `collect`.
- **Network:** subclass `BaseModel`, implement `body`.

## Verify

- `uv run ruff check .` and `uv run pytest`.
- Compare with an exact solution. `tests/exact.py` has the helpers: `summed` adds up
  samples per information set, `Twice` is a small game with three players who move at
  the same time.
- Run the examples; each takes less than a minute.
