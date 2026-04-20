# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-agent reinforcement learning simulation of a competitive rental housing market. Landlord agents learn pricing strategies via PPO (Stable-Baselines3) while heterogeneous tenants make housing decisions through a McFadden conditional logit discrete-choice model. The project studies market outcomes under independent landlord pricing (IPPO).

## Commands

```bash
# Install dependencies (Python 3.10+, uses uv)
uv sync --all-extras

# Run tests
uv run pytest tests/ -v

# Run a single test
uv run pytest tests/test_physics.py -v -k "test_name"

# Run full experiment (edit CONFIG dict in file, then run)
uv run python scripts/simulate.py

# Evaluate trained models (edit CONFIG dict in file, then run)
uv run python scripts/eval.py

# TensorBoard monitoring
uv run tensorboard --logdir tb_logs
```

## Architecture

### Layered Design

1. **Physics Engine** (`src/physics/engine.py`) — Vectorized NumPy simulation core. Manages tenant state as an `(N, 6)` matrix (columns defined in `constants.py`: INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST). Zero Python loops in hot paths (except capacity overflow). Each `step()` ticks leases, identifies shoppers, computes utilities, samples choices via logit, and enforces capacity.

2. **PettingZoo Environment** (`src/environment/`) — Wraps the physics engine for RL training.
   - `housing_env.py` — `ParallelEnv` for IPPO training. Each landlord is an agent with Box(5) obs / Discrete(5) actions.

3. **Training** (`src/training.py`) — PPO training via SB3 + SuperSuit. Exports `train_ippo()` which builds vectorized envs, trains a shared-parameter PPO model, evaluates, and saves results.

4. **Orchestration** (`src/orchestrator.py`) — Central experiment pipeline. `run_single()` coordinates the full sequence: IPPO training → Evaluation → Visualization. `src/sweep.py` builds parameter grids and runs `run_single()` across configs with pause/resume support (Ctrl+C checkpointing).

### Supporting Modules

- `src/dashboard.py` — Rich-based live terminal dashboard. `DashboardCallback` integrates with SB3 to show training progress and live metrics.
- `src/evaluation.py` — Evaluation pipeline. Runs IPPO (policy_mode "shared" or "independent") and optionally an OccupancyRuleAgent ("rule_based") baseline with matched seeds. Writes per-landlord-month panel data to DuckDB via `run_experiment()`. Panel rows are tagged with `policy_mode ∈ {"shared","independent","rule_based"}`.
- `src/analysis/` — Post-experiment analysis: `report.py` (summary generation), `metrics.py` (metric computation), `plots.py` (visualization).

### Config System

`src/config.py` defines `SimulationConfig` dataclass with all tunable parameters. All scripts use dict-based config via `configs_from_dict()` — edit the CONFIG dict in `scripts/simulate.py` or `scripts/eval.py` and run.

### Data Layer

`src/db.py` — DuckDB storage at `results/experiments.duckdb` (new schema, post-pivot). Tables: `runs`, `market_history`, `tenant_history`, `summary_stats`, `experiment_panel`, `experiment_tenant_snapshot`, `run_configs`. `experiment_panel` and `experiment_tenant_snapshot` have a `policy_mode` column ("shared" | "independent" | "rule_based"); `run_configs` records the `policy_mode` of each experiment for analysis joins. Legacy DB at `results/all_experiments.duckdb` with the old `condition` column is untouched.

### Model Zoo

`src/model_zoo.py` — Pretrained weights at `models/zoo/` for warm-starting. IPPO models are N-independent (same obs/action space regardless of landlord count).

### Agents

- `src/agents/base.py` — Rule-based baseline: `OccupancyRuleAgent` (targets vacancy rate). Defines `ACTION_PRICE_MULTIPLIERS` (5 discrete: -5%, -1%, 0%, +1%, +5%).
- `src/agents/rl_agent.py` — SB3 PPO wrapper for trained landlord policies.

### Key Economic Parameters

The tenant decision model uses McFadden conditional logit with: price sensitivity β (scales $/month into utility space), incumbency bonus (status quo bias for renewals), soft affordability threshold at 30% rent-to-income with quadratic penalty, hard ceiling at 50%, and an explicit outside option (exit market) for smooth demand curves.

## Conventions

- Thread pinning: `OMP_NUM_THREADS=1` etc. are set at module level in `training.py` to prevent NumPy/BLAS thread contention with SubprocVecEnv.
- Reward normalization: landlord profit is divided by `(expected_revenue - expected_cost)` for stable PPO training.
- Domain randomization: per-landlord quality is re-drawn each episode reset.
- Price initialization: randomized ±noise around `initial_rent` on reset to create immediate dispersion.
- Active scripts live in `scripts/`; obsolete/CLI-flag scripts are archived in `scripts/archive/`.
