---
description: overall workflow
---

1. Before writing
   Read `Instruction.md` (contracts) and the closest implementation. For a published method, read its paper and code.

2. Branch
   `feat/<topic>`, `fix/<topic>` or `docs/<topic>` from `main`. `main` is always releasable.

3. Write
   Interface first, then the implementation, then its line in the tables of `Instruction.md` and `README.md`.

4. Prove it
   Compare numbers with something independent: an exact solution (`GameTree`), brute force, or a published value.
   - Estimator: unbiased against `GameTree.regrets`, on a game with turns and on one with simultaneous moves.
   - Method: lowers the NashConv of Kuhn poker, and a resumed run equals an unbroken one.
   - Simulator: known value, or a comparison with a second implementation.
   A test that only checks shapes proves nothing.

5. Check
   `uv run ruff check .`, `uv run pytest` (test files can run side by side), all examples, all code blocks of the documents.

6. Commit
   Small conventional commits, one change each.
