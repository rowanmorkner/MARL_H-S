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

### Empirical Calibration

Default parameter values are informed by the empirical housing economics
literature. The table below summarizes the evidence base for each parameter.

| Parameter | Default | Empirical Basis | Key Sources |
|-----------|---------|-----------------|-------------|
| `price_sensitivity` | 0.05 | Rental demand price elasticity estimates range from **-0.3 to -0.7** (long-run); short-run estimates as low as -0.025. The beta coefficient is model-specific (scaled by `income/12000`), but the implied logit elasticities at equilibrium rents should fall in this range. | Hanushek & Quigley (1980); Mayo (1981); Mense (2025) |
| `outside_option_quality` | -2.0 | Calibration parameter; no direct estimate. Combined with `outside_option_cost`, produces exit rates consistent with observed homelessness/doubling-up patterns. Mansur et al. (2002) calibrated a multinomial logit housing model with an explicit homelessness option, the closest structural precedent. | Mansur, Quigley, Raphael & Smolensky (2002) |
| `outside_option_cost` | $800 | Emergency shelter costs range from **$581/mo** (Des Moines) to **$3,530/mo** (Washington DC for families). The $800 value targets the lower end, representing informal alternatives (doubling up, shared housing) rather than formal emergency shelter. | HUD shelter cost data |
| `incumbency_bonus` | 0.3 | Diamond et al. (2019) found rent control reduced tenant mobility by **20%**, revealing strong status quo preference. Annual lease renewal rates are approximately **54%** (RealPage), and the rent gap between new and continuing tenants is **2.5–5.5%** (BLS), implying landlords price in an incumbency discount. Clark & Lisowski (2017) documented loss aversion as a significant driver of stay/move decisions. | Diamond, McQuade & Qian (2019); Clark & Lisowski (2017); BLS rent data |
| `soft_affordability_threshold` | 0.30 | Directly mirrors the **HUD cost-burden standard**, originating from the Brooke Amendment (1969, initially 25%) raised to 30% in 1981. Empirically, households above this threshold spend **35% less on food** and **74% less on healthcare** than non-burdened households. | Herbert, Hermann & McCue (Harvard JCHS); HUD; Larrimore & Schuetz (2017) |
| `burden_steepness` | 50.0 | Calibration parameter; no direct empirical estimate. Produces a ~2.0 util penalty at 50% rent-to-income ratio — large but not prohibitive, consistent with the empirical fact that many low-income tenants pay >50% of income on rent despite significant hardship. | — |
| `brand_pref_weight` | 0.5 | Hedonic regressions find amenity/quality premiums of **2–15% of rent** (Bayer et al. 2007). The NMHC/Grace Hill 2024 survey (172,703 renters) found willingness to pay **$50–60/mo** for specific amenities. The interaction form `brand_pref * quality` follows Berry, Levinsohn & Pakes (1995) for heterogeneous taste in differentiated products. Brand preference uses a **direction × magnitude** decomposition: sign is a random ±1 (Hotelling-style horizontal taste), magnitude is income-correlated via `softplus(income_corr * z_log_income + noise)`. | Bayer, Ferreira & McMillan (2007); NMHC/Grace Hill (2024) |
| `brand_pref_income_corr` | 0.5 | Strength of the income → quality sensitivity link. Higher-income households sort into higher-quality housing (Bayer et al. 2007), producing positive income–quality correlation in hedonic models. At 0.5, a 1-SD increase in log-income raises brand_pref by ~0.5 before softplus. | Bayer, Ferreira & McMillan (2007) |
| `brand_pref_noise` | 0.3 | Residual idiosyncratic taste variation (sigma of noise term). Captures unobserved preference heterogeneity beyond income effects, consistent with the substantial unexplained variance in hedonic regressions (typical R² of 0.6–0.8). | — |

brand_pref_income_corr = 0.5 — This is the weakest link. The qualitative direction is well-established: Bayer, Ferreira & McMillan (2007) document strong income-based sorting into neighborhood/housing   

quality, and BLP-style discrete choice models (Berry, Levinsohn & Pakes 1995) routinely include income × quality interactions. But the specific coefficient of 0.5 (meaning a 1-SD increase in log-income    
raises the pre-softplus input by 0.5) isn't derived from a specific empirical estimate. It's a calibration guess.                                                                                              
                                                                                                                                                                                                               
brand_pref_noise = 0.3 — Slightly better motivated. At 0.3 noise vs 0.5 signal, income explains ~73% of brand_pref variance (0.5²/(0.5²+0.3²)). Hedonic regressions typically get R² of 0.6–0.8 for housing
quality preferences, so this ratio is at least in the right neighborhood.

What you could do to pick better values:
1. Run a sensitivity sweep over brand_pref_income_corr ∈ [0.2, 0.5, 0.8] and brand_pref_noise ∈ [0.1, 0.3, 0.5] to see how much equilibrium outcomes change
2. Target a specific observable: e.g., calibrate so the income–rent correlation in the simulation matches your Census city data (~0.3–0.5 for most US metros)
3. Back out from Bayer et al.'s WTP elasticities: their income elasticity of WTP for school quality is ~0.5–0.7, which suggests the income_corr isn't wildly off, but the mapping from their structural model to this reduced-form coefficient isn't clean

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

8. **Hanushek, E. A., & Quigley, J. M.** (1980). What is the price elasticity
   of housing demand? *Review of Economics and Statistics*, 62(3), 449-454.
   — Housing Allowance Demand Experiment data yielding short-run rental price
   elasticities of -0.12 to -0.16 and longer-run estimates of -0.45 to -0.64.

9. **Mayo, S. K.** (1981). Theory and estimation in the economics of housing
   demand. *Journal of Urban Economics*, 10(1), 95-116.
   — Survey of housing demand literature finding renter price elasticities
   typically in the range -0.25 to -0.70.

10. **Mense, A.** (2025). The impact of new housing supply on the distribution
    of rents. *Journal of Political Economy Macroeconomics*, 3(1).
    — Short-run rental demand price elasticity of -0.025 using German data,
    highlighting extreme short-run inelasticity.

11. **Mansur, E. T., Quigley, J. M., Raphael, S., & Smolensky, E.** (2002).
    Examining policies to reduce homelessness using a general equilibrium model
    of the housing market. *Journal of Urban Economics*, 52(2), 316-340.
    — Multinomial logit housing choice model with explicit homelessness option;
    closest structural precedent for the outside option specification.

12. **Diamond, R., McQuade, T., & Qian, F.** (2019). The effects of rent
    control expansion on tenants, landlords, and inequality: Evidence from San
    Francisco. *American Economic Review*, 109(9), 3365-3394.
    — Rent control reduced tenant mobility by 20%, providing revealed-preference
    evidence for incumbency value and switching costs.

13. **Herbert, C. E., Hermann, A., & McCue, D.** Measuring housing
    affordability: Assessing the 30 percent of income standard. Joint Center
    for Housing Studies, Harvard University.
    — Critical assessment of the HUD 30% threshold, noting its institutional
    origins and limitations across household types.

14. **Larrimore, J., & Schuetz, J.** (2017). Assessing the severity of rent
    burden on low-income families. FEDS Notes, Federal Reserve Board.
    — Bottom-quintile renters spend over 50% of income on rent with less than
    $500/month remaining; documents worsening burden since 2000.

15. **Bayer, P., Ferreira, F., & McMillan, R.** (2007). A unified framework
    for measuring preferences for schools and neighborhoods. *Journal of
    Political Economy*, 115(4), 588-638.
    — Estimates willingness to pay for neighborhood quality attributes using
    ~250,000 Bay Area households; documents considerable preference
    heterogeneity supporting the brand_pref interaction term.

## License

MIT


# ── Market Structure ──
    "num_landlords": 10,
    "num_tenants": 1000,
    "num_steps": 120,
    "seed": 42,

    # ── Economics ──
    
    "price_floor": 500.0,
    "price_ceiling": 10_000.0,
    "initial_rent": 1000.0,
    "marginal_cost": 350.0,
    "avg_yearly_income": 65_000.0,
    "moving_cost": 1500.0,
    "affordability_ratio": 0.50,
    "lease_term_months": 12,
    "excess_supply_ratio": 0.20,
    "initial_price_noise": 0.30,    # ±30% around initial_rent on reset
    "price_sensitivity": 0.05,
    "outside_option_quality": -2.0,
    "outside_option_cost": 800.0,
    "incumbency_bonus": 0.3,
    "soft_affordability_threshold": 0.30,
    "burden_steepness": 50.0,
    "brand_pref_weight": 0.5,
    "brand_pref_income_corr": 0.5,
    "brand_pref_noise": 0.3,
    "logit_temperature": 1.0,
    "quality_baseline": 5.0,

    # ── Hub ──
    "hub_reward_variant": "linear", #
    "hub_reward_alpha": 2.0,
    "hub_compliance_threshold": 0.5,
    "hub_compliance_beta": 0.5,
    "landlord_compliance_bonus": 0.02,  # Small reward for following hub rec

    # ── Treatment Mode ──
    # "two_level": hub recommends, landlords decide (original MARL)
    # "direct":    hub sets all prices directly (RealPage model)
    # "partial":   hub controls K landlords, rest use frozen IPPO
    "treatment_mode": "partial",
    "num_adopted": 5,  # K: number of hub-controlled landlords (partial mode)

    # ── Control Training ──
    "control_episodes": 1000,
    "control_lr": 3e-4,
    "control_batch_size": 1920,

    # ── Treatment Training ──
    # With alternating optimization each epoch should be moderate;
    # total compute ≈ outer_epochs × (landlord_steps + hub_steps)
    "outer_epochs": 15,
    "landlord_steps": 2_000_000,   # per-epoch: enough for independents to adapt
    "hub_steps": 250_000,        # per-epoch: hub refines against updated IPPO
    "treatment_lr": 3e-4,
    "hub_lr": 3e-4,
    "treatment_batch_size": 480, # hub buffer = 120×16 = 1920, 4 grad steps

    # ── Convergence ──
    "convergence_window": 4,     
    "reward_var_threshold": 0.01,
    "compliance_slope_threshold": 0.001,
    "price_cv_threshold": 0.02,

    # ── Hub Architecture ──
    "hub_arch": "attention",  # "mlp" or "attention"
    "hub_embed_dim": 32,
    "hub_num_heads": 2,

    # ── Shared ──
    "num_envs": 16,
    "zoo_warmstart": True,        # Load pretrained weights from models/zoo/
    "zoo_finetune_ratio": 0.20,    # Fine-tune for x% of episodes when warm-starting

    # ── Evaluation ──
    "eval_episodes": 5,
    "eval_steps": 120,

    # ── Output ──
    "tensorboard": True,