---
trigger: always_on
---

# Constraints

## 1. A General, Public Library

- English only: code, comments, documentation, commit messages.
- Games and examples are generic (cards, matrices, a pond, a chase). A game for a particular application, its data and its vocabulary belong in a repository of their own that imports this one.
- No personal data, absolute paths, run folders, checkpoints or data files.

## 2. No Defensive Code

- Trust the types. No checks of arguments that the signature already describes.
- No `try` blocks around logic or imports. Let errors show where they happen.
- Raise only where a mistake would otherwise give wrong numbers silently.

## 3. Methods From Papers

- Read the paper and, if there is one, the authors' code before writing. Name the paper in the class docstring.
- If something differs from the paper on purpose, the docstring says what and why.

## 4. Cleanliness

- Return early; no `else` after `return`.
- Comments say why, not what. No history ("changed from ...").
- Commits: `<type>(<scope>): <imperative summary>`, e.g. `feat(cfr): add outcome sampling`. Only the functional change, no reasoning.
