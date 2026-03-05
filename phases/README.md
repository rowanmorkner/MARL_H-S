# Execution Phases — Hub-and-Spoke Collusion Experiment

## Overview

These phase documents break down the design doc into an executable plan for completing the hub-and-spoke treatment group and running the full experiment. Phases are roughly sequential, though some tasks within later phases can be parallelized.

## Phase Summary

| Phase | Name | Priority | Effort | Status |
|-------|------|----------|--------|--------|
| **1** | [Hub-Spoke Infrastructure](phase1_hub_spoke_infrastructure.md) | P0 | 3-5 days | Not started |
| **2** | [Two-Level Training Loop](phase2_two_level_training.md) | P0 | 3-4 days | Not started |
| **3** | [Training Runs](phase3_training_runs.md) | P0 | 2-3 days | Not started |
| **4** | [Evaluation Pipeline](phase4_evaluation_pipeline.md) | P0 | 2-3 days | Not started |
| **5** | [Statistical Analysis](phase5_statistical_analysis.md) | P0 | 2-3 days | Not started |
| **6** | [Plots & Reporting](phase6_plots_and_reporting.md) | P0 | 1-2 days | Not started |
| **7** | [Scale & Calibration](phase7_scale_and_calibration.md) | P1 | 3-4 days | Not started |
| **8** | [Robustness & Extensions](phase8_robustness_extensions.md) | P2 | 4-5 days | Not started |

**Total estimated effort:** ~20-29 days (P0 only: ~14-20 days)

## Dependency Graph

```
Phase 1 (Infrastructure)
    ├──► Phase 2 (Training Loop)
    │        └──► Phase 3 (Training Runs)
    │                 └──► Phase 4 (Evaluation)
    │                          ├──► Phase 5 (Statistics)
    │                          ├──► Phase 6 (Plots)
    │                          └──► Phase 8 (Robustness)
    │
    └──► Phase 7 (Scale & Calibration) ← can start early, blocks final re-run
```

## Critical Path
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5

Everything else can be parallelized or deferred.

## What's Already Built (Control Group)
- PhysicsEngine (vectorized NumPy tenant simulation)
- HousingMarketEnv (PettingZoo ParallelEnv, 5-dim obs)
- BaseAgent / RandomAgent / OccupancyRuleAgent / RLAgent
- IPPO training pipeline (SB3 + SuperSuit)
- Data collection + DuckDB persistence
- Analysis suite (13 plot types, metrics, report generation)
- Sanity checks, unit tests (~40), Modal sweep infrastructure

## New Files to Create
```
src/environment/hub_spoke_env.py      # Phase 1
src/environment/hub_training_env.py   # Phase 1
src/agents/hub_agent.py               # Phase 1
src/agents/hub_attention.py           # Phase 8 (optional)
src/analysis/statistical.py           # Phase 5
scripts/train_two_level.py            # Phase 2
scripts/run_experiment.py             # Phase 4
scripts/statistical_analysis.py       # Phase 5
scripts/generate_figures.py           # Phase 6
tests/test_hub_spoke_env.py           # Phase 1
tests/test_hub_training_env.py        # Phase 1
tests/test_hub_agent.py               # Phase 1
tests/test_two_level_training.py      # Phase 2
```

## Existing Files to Modify
```
src/config.py          # Phase 1 (hub params)
src/callbacks.py       # Phase 1 (hub telemetry)
src/training.py        # Phase 2 (hub training functions)
src/analysis/metrics.py # Phase 5 (Lerner, compliance, welfare)
src/analysis/plots.py  # Phase 6 (comparison plots)
src/db.py              # Phase 4 (experiment schema)
scripts/collect_data.py # Phase 4 (hub model support)
```
