[x] TODO_1 - revise reward functions in design doc to match current implementation.

## Pylance Type Issues

### Crash-Risk None Guards
[x] TODO_2 - housing_env.py:159,284 — `self._engine` is Optional, accessed without None guard in `step()` and `_get_observation()`
[x] TODO_3 - housing_env.py:260,278,285,294 — `self._last_result` is Optional, dereferenced without None guard in `_compute_revenue()` and `_get_observation()`
[x] TODO_4 - db.py:115,118,120,165 — `fetchone()[0]` subscripted without None guard (`fetchone()` returns `tuple | None`)
[x] TODO_5 - training.py:35,51 — `_actions` never declared in `__init__`, only assigned in `step_async()` (attribute possibly undefined)

### Type Annotation Gaps
[x] TODO_6 - callbacks.py:27 — `_unwrap_housing_env` missing param and return type annotations
[x] TODO_7 - callbacks.py:102,112,131 — `self._housing_env` typed as Optional after init guard; narrow type or assert not None in `_on_step`
[x] TODO_8 - training.py:53,66,72,76 — `step_wait`, `env_is_wrapped`, `env_method`, `get_attr` missing annotations
[x] TODO_9 - agents/base.py:106,133 — `**kwargs` untyped
[x] TODO_10 - agents/base.py:77 — `np.clip` returns `np.floating[Any]`, assigned to `float`; wrap with `float()`

### Dead Code / Deprecated Usage
[x] TODO_11 - callbacks.py:20 — `Path`, `Optional` imported but unused
[x] TODO_12 - physics/engine.py:142 — `cannot_afford` assigned but never read
[x] TODO_13 - physics/engine.py:18,556 — `typing.Tuple` deprecated; use built-in `tuple`
