# MARL Housing Market Simulation

A multi-agent reinforcement learning simulation of a competitive rental housing
market. Landlord agents learn pricing strategies via PPO while a population of
heterogeneous tenants makes housing decisions through an economically grounded
discrete-choice model.

# regression 

one regression with multiple dummies for which version of the model is being used. (which universe) 

## Quick Start

```bash
# Install dependencies (requires Python 3.10+)
uv sync --all-extras

# Run tests
uv run pytest tests/ -v

# Train landlord agents (short run)
uv run python scripts/train_ippo.py --episodes 50 --tensorboard tb_logs

# Collect simulation data with a trained model
uv run python scripts/collect_data.py \
  --agent-type RLAgent \
  --model-path models/ippo_default/ippo_model.zip \
  --num-steps 120
```

See [instructions.md](instructions.md) for the full CLI reference.

## Architecture

```
src/
  config.py              # SimulationConfig dataclass + CLI arg helpers
  training.py            # PPO training loop orchestration
  callbacks.py           # TensorBoard economic telemetry
  physics/
    engine.py            # Vectorized tenant decision engine (NumPy)
    constants.py         # Tenant matrix column indices
  environment/
    housing_env.py       # PettingZoo ParallelEnv wrapper
  agents/
    base.py              # OccupancyRuleAgent, RandomAgent baselines
    rl_agent.py          # SB3 PPO wrapper for trained landlord policies
  analysis/              # Post-hoc analysis utilities
scripts/
  train_ippo.py          # Entry point for IPPO training
  collect_data.py        # Entry point for data collection / simulation
  analyze.py             # Plotting and analysis
  benchmark.py           # Performance benchmarking
  sweep_modal.py         # Hyperparameter sweep on Modal
tests/
  test_agents.py         # Agent integration tests
  test_physics.py        # Physics engine unit tests
```

### Key Components

**Physics Engine** (`src/physics/engine.py`) — The core simulation loop.
Handles tenant initialization, lease expiration, utility computation, and
probabilistic choice. Fully vectorized with NumPy; zero Python loops in hot
paths.

**Housing Environment** (`src/environment/housing_env.py`) — PettingZoo
`ParallelEnv` that wraps the physics engine. Landlord agents observe occupancy,
revenue, and market conditions; their action space is a continuous price
adjustment.

**Agents** — Landlords can be rule-based (`OccupancyRuleAgent` adjusts prices
toward a target vacancy rate), random, or RL-trained (`RLAgent` wraps a
Stable-Baselines3 PPO policy). Tenants are not RL agents; they follow the
economic decision model described below.

## Tenant Decision Model

Tenants choose among landlords (or exit the market) using a **McFadden
conditional logit** (McFadden, 1973). Each tenant *i* evaluates every landlord
*j* plus an outside option, then selects probabilistically based on the
resulting utilities.

### Utility Specification

For a tenant moving to a **new landlord**:

```
U_move(i,j) = quality(i,j) - beta * price_j / income_scale_i
             - switching_cost(i) - burden_penalty(i,j)
```

For a tenant **renewing** at their current landlord:

```
U_stay(i,j) = quality(i,j) - beta * renewal_j / income_scale_i
             + incumbency_bonus - burden_penalty(i,j)
```

For the **outside option** (exit market):

```
U_outside(i) = outside_quality - beta * outside_cost / income_scale_i
```

Where:

| Term | Description | Grounded in |
|------|-------------|-------------|
| `quality(i,j)` | Baseline housing quality + brand preference interaction | Rosen (1974) |
| `beta` | Price sensitivity coefficient scaling $/month into utility space | McFadden (1973) |
| `income_scale` | `income / 12000`; higher income = less price sensitive | Standard in discrete choice |
| `switching_cost` | Amortized moving cost + commute disutility | Wheaton (1990) |
| `incumbency_bonus` | Status quo bias for staying at current landlord | Genesove & Mayer (2001) |
| `burden_penalty` | Quadratic penalty above 30% rent-to-income ratio | HUD cost-burden threshold |
| `outside_option` | Explicit "exit market" alternative creating smooth demand | Arnott (1989) |

### Choice Probabilities

Probabilities follow the standard logit:

```
P(i chooses j) = exp(U_ij / T) / sum_k exp(U_ik / T)
```

where *T* is the logit temperature (higher = more random). Tenants are
sampled from these probabilities, and capacity constraints are enforced via
a sequential allocation pass.

### Design Rationale

The original model had a ~185:1 scale mismatch between price disutility and
quality, making the logit nearly deterministic. The `price_sensitivity`
coefficient (beta = 0.05) rescales dollar terms into the same order of
magnitude as quality (~5 utils), producing realistic choice probabilities.

The explicit outside option replaces a hard affordability cliff with smooth
downward-sloping demand. Low-income tenants exit at empirically realistic rates
(~1% for median income, ~40% for severely cost-burdened tenants).

## References

The tenant decision model draws on the following economic literature:

1. **McFadden, D.** (1973). Conditional logit analysis of qualitative choice
   behavior. In P. Zarembka (Ed.), *Frontiers in Econometrics* (pp. 105-142).
   Academic Press.
   — Foundation of the discrete choice framework. Tenants evaluate all options
   via a linear-in-parameters utility function and choose probabilistically.

2. **Rosen, S.** (1974). Hedonic prices and implicit markets: Product
   differentiation in pure competition. *Journal of Political Economy*, 82(1),
   34-55.
   — Theoretical basis for the brand/quality differentiation term. Each
   landlord offers a bundle of hedonic attributes; tenant heterogeneity in
   preferences creates differentiated demand.

3. **Arnott, R.** (1989). Housing vacancies, thin markets, and idiosyncratic
   tastes. *Journal of Real Estate Finance and Economics*, 2(1), 5-30.
   — Motivates the explicit outside option. An "exit market" alternative
   creates smooth downward-sloping demand rather than a binary
   affordable/unaffordable cliff.

4. **Wheaton, W. C.** (1990). Vacancy, search, and prices in a housing market
   matching model. *Journal of Political Economy*, 98(6), 1270-1292.
   — Search and switching cost framework. Moving costs create friction that
   generates realistic vacancy rates and dampens price volatility.

5. **Genesove, D., & Mayer, C.** (2001). Loss aversion and seller behavior:
   Evidence from the housing market. *Quarterly Journal of Economics*, 116(4),
   1233-1260.
   — Empirical evidence for status quo bias / loss aversion in housing
   decisions. Motivates the incumbency bonus for lease renewals.

6. **Clark, W. A. V., & Lisowski, W.** (2017). Prospect theory and the
   decision to move or stay. *Proceedings of the National Academy of Sciences*,
   114(36), E7432-E7440.
   — Extends prospect theory to residential mobility. Tenants exhibit
   asymmetric sensitivity to gains vs. losses relative to their current
   housing situation, supporting the incumbency bonus mechanism.

7. **U.S. Department of Housing and Urban Development (HUD)**. Cost burden
   definition: households paying more than 30% of income on housing are
   considered cost-burdened.
   — Basis for the soft affordability threshold at 30% rent-to-income ratio,
   above which tenants experience progressive disutility.

## License

MIT
