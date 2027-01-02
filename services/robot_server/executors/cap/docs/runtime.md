# Gym CaP Python runtime

Gym creates and resets the simulator and executes the submitted entry file once.
Use top-level statements and assign a JSON-compatible summary to `result`. Each episode has a fresh module cache.
The CaP worker checks each module when it loads it.

## Imports and names

- Use `import math` without an alias, or explicit package-relative imports, for example `from .helpers import _center`. Include every imported module in the submitted files.
- Single-underscore helper names and local variables are supported. Double-underscore names, star imports and private attributes are blocked.
- `getattr` and `hasattr` accept only public Python identifiers. Use `isinstance` with available types.
- Functions, loops, comprehensions and try/except are available. Classes, async functions, with statements, global, nonlocal and del are unavailable.
- The environment provides read-only sensor arrays. Use their indexing, slicing, `.shape`, `.tolist()` and reductions such as `.mean(axis=0)`. External imports including NumPy, host files, network access, simulator internals, rewards and task success predicates are outside the public API.

## Available builtins

`AttributeError`, `Exception`, `IndexError`, `KeyError`, `NameError`, `OverflowError`, `RuntimeError`, `StopIteration`, `TypeError`, `ValueError`, `abs`, `all`, `any`, `bool`, `dict`, `enumerate`, `float`, `getattr`, `hasattr`, `int`, `isinstance`, `iter`, `len`, `list`, `max`, `min`, `next`, `print`, `range`, `reversed`, `round`, `set`, `sorted`, `str`, `sum`, `tuple`, `zip`

See [api-reference.md](api-reference.md) for the injected tools, constructors and returned attributes.
