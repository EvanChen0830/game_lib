---
trigger: always_on
---

# Style

- Google style docstrings for modules, classes and public functions. Constructor arguments are documented in the class docstring.
- Tensors are described by shape: `[N, P, size]`. The letters are those of `Instruction.md`, section 3.
- Python 3.11 annotations (`list[str] | None`), no `Any`.
- Imports: standard library, third party, `game_lib`; always absolute.
- Lines of at most 100 characters. `uv run ruff check .` must pass.
- Plain words: "how often every head is drawn evenly", not "exploration epsilon hyperparameter".
