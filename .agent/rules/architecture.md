---
trigger: always_on
---

# Architecture

## 1. Where Things Go

- An interface goes to `core/`, an implementation to the folder of its kind. Shared code never asks which subclass it has; add a method to the interface instead of an `if`.
- `core/` imports nothing from other folders except `storage/run_folder.py`. `cfr/` and `marl/` do not import each other.
- A small rule is a function argument (a lambda), a changed behaviour is an overridden method. Offer both only where users change it often.

## 2. States Are Data

- A simulator never remembers a running game. Everything that changes is in the `State`.
- Every random number comes from `stream(seed, clock, purpose)`. No global generators, no `torch.rand` without a generator made from the seed.
- Networks are created by functions (`model_fn`) inside `create(model_fn, seed, device)`, so that first weights follow from the seed too.

## 3. Learning Rules

- `collect` plays and measures, `update` learns. Nothing else changes a method.
- What a method has learned is in its `state_dict`, including its estimator's.
- Versions of a policy that others may hold are never changed afterwards; make a new network or copy.

## 4. Performance

- Work on whole batches. Loop over steps, seats, heads or versions, never over games.
- `arena.run(..., consume=True)` when nobody needs the old states.
