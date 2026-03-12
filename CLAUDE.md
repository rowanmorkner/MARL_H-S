# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-agent reinforcement learning simulation of a competitive rental housing market. Landlord agents learn pricing strategies via PPO (Stable-Baselines3) while heterogeneous tenants make housing decisions through a McFadden conditional logit discrete-choice model. The project studies how a centralized "Hub" (modeling RealPage-style algorithmic pricing) affects market outcomes when coordinating landlord prices.

## Commands

```bash
# Install dependencies (Python 3.10+, uses uv)
uv sync --all-extras

# Run tests
uv run pytest tests/ -v

# Run a single test

uv run pytest tests/test_physics.py -v -k "test_name"

# Train control group (IPPO, independent landlords)
uv run python scripts/train_ippo.py --episodes 500

# Train treatment group (Hub + landlords, alternating optimization)
uv run python scripts/train_two_level.py

# Run full experiment (edit CONFIG dict in file, then run)
uv run python scripts/simulate.py

# Evaluate trained models (edit CONFIG dict in file, then run)
uv run python scripts/eval.py

# Collect simulation data with a trained model
uv run python scripts/collect_data.py --model ippo_1

# TensorBoard monitoring
uv run tensorboard --logdir tb_logs
```

## Architecture

### Layered Design

1. **Physics Engine** (`src/physics/engine.py`) — Vectorized NumPy simulation core. Manages tenant state as an `(N, 6)` matrix (columns defined in `constants.py`: INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST). Zero Python loops in hot paths (except capacity overflow). Each `step()` ticks leases, identifies shoppers, computes utilities, samples choices via logit, and enforces capacity.

2. **PettingZoo Environments** (`src/environment/`) — Wrap the physics engine for RL training. Multiple env variants:
   - `housing_env.py` — Base `ParallelEnv` for IPPO training (control group). Each landlord is an agent with Box(5) obs / Discrete(5) actions.
   - `hub_spoke_env.py` — Two-level: Hub recommends actions, landlords decide whether to comply.
   - `hub_direct_env.py` — Hub sets all prices directly (single-agent Gymnasium env).
   - `hub_partial_env.py` — Hub controls K of N landlords; rest use frozen IPPO (single-agent Gymnasium env). Models partial RealPage adoption.
   - `partial_ippo_env.py` — ParallelEnv variant for independent landlords competing alongside hub-controlled ones.

3. **Training** (`src/training.py`) — PPO training via SB3 + SuperSuit. Exports mode-specific functions: `train_ippo()`, `train_hub()`, `train_hub_direct()`, `train_hub_partial()`, `train_partial_two_level()`. Key pattern for two-level mode: alternating optimization freezes Hub → trains landlords → freezes landlords → trains Hub → evaluates → checks convergence. Includes `freeze_policy()`/`thaw_policy()` utilities.

4. **Orchestration** (`src/orchestrator.py`) — Central experiment pipeline. `run_single()` coordinates the full sequence: Control training → Treatment training (dispatched by `treatment_mode`) → Paired evaluation → Visualization. `src/sweep.py` builds parameter grids and runs `run_single()` across configs with pause/resume support (Ctrl+C checkpointing).

### Supporting Modules

- `src/convergence.py` — `ConvergenceChecker` for early stopping in alternating optimization. Tracks reward variance, compliance slope, and price CV.
- `src/distributions.py` — `BatchedMultiCategorical` replaces SB3's `MultiCategoricalDistribution` for hub policies with `MultiDiscrete([5]*N)` action spaces. 10-17x speedup by vectorizing N categoricals into one batched distribution.
- `src/dashboard.py` — Rich-based live terminal dashboard. `DashboardCallback` integrates with SB3 to show training progress, epoch stats, and live metrics.
- `src/analysis/` — Post-experiment analysis: `report.py` (summary generation), `metrics.py` (metric computation), `plots.py` (visualization).

### Treatment Modes

The `treatment_mode` config field controls the experimental condition:
- `"two_level"` — Hub recommends, landlords decide (original MARL design)
- `"direct"` — Hub sets all prices directly (full algorithmic pricing)
- `"partial"` — Hub controls K landlords (`num_adopted`), rest use frozen IPPO

### Config System

`src/config.py` defines `SimulationConfig` dataclass with all tunable parameters. CLI arg helpers (`add_simulation_args`, `sim_config_from_args`) keep train/collect scripts in sync. Note: adding a new config field requires updating three places (dataclass, arg parser, arg-to-config mapping).

`scripts/simulate.py` uses a CONFIG dict instead of CLI args — edit the dict and run.

### Data Layer

`src/db.py` — DuckDB storage at `results/all_experiments.duckdb`. Tables: `runs`, `market_history`, `tenant_history`, `summary_stats`, `experiment_panel`. All simulation data flows: simulation → DuckDB → analysis/plots.

### Model Zoo

`src/model_zoo.py` — Pretrained weights at `models/zoo/` for warm-starting. IPPO models are N-independent (same obs/action space regardless of landlord count). Hub attention models have N-independent feature extractors; only the action head changes with K.

### Agents

- `src/agents/base.py` — Rule-based baselines: `OccupancyRuleAgent` (targets vacancy rate), `RandomAgent`. Defines `ACTION_PRICE_MULTIPLIERS` (5 discrete: -5%, -1%, 0%, +1%, +5%).
- `src/agents/rl_agent.py` — SB3 PPO wrapper for trained landlord policies.
- `src/agents/hub_agent.py` — Hub PPO wrapper with `recommend()` interface.
- `src/agents/hub_attention.py` — Attention-based hub architecture that pools over variable-length landlord sequences.

### Key Economic Parameters

The tenant decision model uses McFadden conditional logit with: price sensitivity β (scales $/month into utility space), incumbency bonus (status quo bias for renewals), soft affordability threshold at 30% rent-to-income with quadratic penalty, hard ceiling at 50%, and an explicit outside option (exit market) for smooth demand curves.

## Conventions

- Thread pinning: `OMP_NUM_THREADS=1` etc. are set at module level in `training.py` to prevent NumPy/BLAS thread contention with SubprocVecEnv.
- Reward normalization: landlord profit is divided by `(expected_revenue - expected_cost)` for stable PPO training.
- Domain randomization: per-landlord quality is re-drawn each episode reset.
- Price initialization: randomized ±noise around `initial_rent` on reset to create immediate dispersion.
- Batched distributions: Hub policies use `BatchedMultiCategorical` (in `src/distributions.py`) instead of SB3's default `MultiCategoricalDistribution` for performance. Injected via `_inject_batched_distribution()` in `training.py`.
- Scripts live in `scripts/`; obsolete scripts are archived in `scripts/archive/`.
