## Pylance Issues — Round 2

### Regressions from our type annotations
[x] TODO_14 - callbacks.py — `Any` param type + `from __future__ import annotations` + `TYPE_CHECKING` import
[x] TODO_15 - training.py — `VecEnvIndices` for `indices` params
[x] TODO_16 - training.py — `seed()` returns `Sequence[int | None]`

### Pre-existing issues
[x] TODO_17 - plots.py — `Figure`/`Axes` imported from `matplotlib.figure`/`matplotlib.axes`
[x] TODO_18 - plots.py — pandas `.values` → `.to_numpy()`
[x] TODO_19 - housing_env.py — replaced `@lru_cache` with cached instance attributes
[x] TODO_20 - report.py — `cast(dict, ...)` for `read_csv` dtype arg
[x] TODO_21 - training.py — `np.asarray(obs)` for `model.predict()`
[x] TODO_22 - sanity_check.py — `List[BaseAgent]` → `Sequence[BaseAgent]`
[x] TODO_23 - test_physics.py — initialized `result1`/`result2` before loop

### Cannot fix (environmental — needs package install)
- `modal` unresolved (scripts/download_results.py, scripts/sweep_modal.py + .starmap)
- `duckdb` unresolved (src/analysis/report.py, src/db.py)
- `pytest` unresolved (tests/test_agents.py, tests/test_physics.py)
