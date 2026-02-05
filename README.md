# MARL Economics Capstone: Algorithmic Pricing & Tacit Collusion

## Project Overview & Goals

### Research Question
**Does a shared pricing algorithm cause tacit collusion among competing landlords?**

This project investigates the "RealPage Hypothesis" — the claim that when multiple competing landlords delegate pricing decisions to a common algorithmic system, the resulting prices are higher than competitive equilibrium, even without explicit coordination.

### Hypotheses

**Null Hypothesis (H₀)**: Prices under shared algorithmic pricing are statistically indistinguishable from competitive equilibrium prices produced by independent agents.

**Alternative Hypothesis (H₁)**: Shared algorithmic pricing produces systematically higher prices than independent competitive agents, indicating tacit collusion.

---

## Technical Architecture

### Libraries & Dependencies
- **Python 3.10+**: Core runtime
- **NumPy**: Tenant matrix operations and numerical computation
- **PettingZoo (Parallel API)**: Multi-agent reinforcement learning environment
- **Stable Baselines3 (PPO/IPPO)**: Policy optimization algorithms
- **Pandas**: Data manipulation and analysis
- **Statsmodels**: Statistical hypothesis testing
- **Streamlit**: Results visualization and interactive dashboard

### Scalability Design
The simulation uses an **aggregation trick** where each agent observes the mean competitor price rather than individual prices. This allows the environment to scale from N=2 to N=200+ landlords without exponential growth in observation space.

---

## Tenant Matrix Specification

Tenants are represented as a NumPy matrix of shape `(N_Tenants, 6)`:

| Column | Attribute | Type | Description |
|--------|-----------|------|-------------|
| 0 | Income | Float | Annual household income (Log-Normal distribution) |
| 1 | Current_Rent | Float | Current monthly rent paid |
| 2 | Landlord_ID | Integer | ID of current building owner |
| 3 | Lease_Timer | Integer | Months remaining on lease (0-12), tenant is locked unless ≤0 |
| 4 | Brand_Pref | Float | Preference for Firm A vs B (Normal distribution, captures non-price loyalty) |
| 5 | Commute_Cost | Float | Distance-based switching cost (0-1 scale) |

### Initialization Logic
- **Income**: Log-Normal distribution (mean ~$65,000, sigma 0.5)
- **Current_Rent**: ~30% of monthly income (affordability constraint)
- **Landlord_ID**: Random or weighted distribution across landlords
- **Lease_Timer**: Uniform 1-12 (staggered lease cohorts prevent mass migration)
- **Brand_Pref**: Standard Normal N(0, 1)
- **Commute_Cost**: Location-based assignment (0-1 scale)

---

## Tenant Decision Process (Physics Step)

Each simulation time step represents **1 month**. The tenant decision process follows these stages:

### 1. Tick Lease Timers
Decrement `Lease_Timer` for all tenants by 1.

### 2. Identify Active Shoppers
Filter tenants where `Lease_Timer ≤ 0`. Only these tenants can make housing decisions this step.

### 3. Affordability Check
For each active shopper, exclude any landlord options where:
```
Price > 0.4 × (Income / 12)
```
This enforces a 40% rent-to-income ceiling.

### 4. Utility Calculation (Logit Model)
For each active shopper, calculate utility for each option:

- **Renewal Utility**: `U_renew = Quality_current - Price_renewal`
- **Move Utility**: `U_move = Quality_competitor - Price_street - Moving_Cost`

Where:
- `Quality` incorporates brand preference and amenities
- `Moving_Cost` includes commute cost changes and fixed switching costs

### 5. Probabilistic Choice
Convert utilities to choice probabilities using the logit formula:
```
P(choice_i) = exp(U_i) / Σ exp(U_j)
```

### 6. State Update
For tenants who move:
- Assign new `Landlord_ID`
- Reset `Lease_Timer` to 12

---

## Agent Specifications

### Independent Landlords (Control Group)

Each landlord operates as an independent RL agent, representing competitive market behavior.

#### Observation Space (~5 dimensions)
| Observation | Description | Range |
|-------------|-------------|-------|
| My_Occupancy_Rate | Fraction of owned units occupied | [0, 1] |
| My_Avg_Rent | Average rent across portfolio (normalized) | [0, 1] |
| My_Expiry_Risk | % of revenue from leases expiring next turn | [0, 1] |
| Market_Mean_Price | Public market average rent | Normalized |
| Market_Est_Vacancy | Public vacancy rate estimate | [0, 1] |

#### Action Space (Discrete 5)
| Action | Price Adjustment |
|--------|------------------|
| 0 | Panic Cut (-5%) |
| 1 | Small Cut (-1%) |
| 2 | Hold (0%) |
| 3 | Small Hike (+1%) |
| 4 | Aggressive Hike (+5%) |

### Hub / RealPage Agent (Treatment Group)

A single centralized agent that receives private information from and issues pricing commands to all subscribing landlords.

#### Observation Space
Concatenated private states of all client landlords:
```
[FirmA_Occ, FirmA_Expiry, FirmB_Occ, FirmB_Expiry, ...]
```

#### Action Space (Multi-Discrete)
Simultaneous price commands for all clients. Each client receives one of the 5 discrete actions.

---

## Economic Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Lease Term | 12 months | Standard residential lease |
| Switching Cost | ~$1,500 | Moving expenses, security deposits |
| Marginal Cost | ~$350/unit/month | Maintenance, taxes, utilities |
| Price Elasticity | -0.6 | Inelastic housing demand |
| Starting Vacancy | ~7% | Healthy market baseline |

---

## Development Roadmap

### Phase 1: Physics Engine
- Initialize tenant matrix with proper distributions
- Implement tenant decision logic (utility calculation, probabilistic choice)
- Build time-step mechanics (lease ticking, state updates)

### Phase 2: Sanity Check
- Create "dumb" baseline agents (random, rule-based)
- Validate equilibrium behavior
- Ensure no degenerate outcomes (mass vacancy, infinite prices)

### Phase 3: RL Interface
- PettingZoo Parallel API compliance
- Observation and action space wrappers
- Reward function design (profit-based)

### Phase 4: Independent AI Training
- Single-agent training against scripted opponents
- Multi-agent competitive training (IPPO)
- Convergence analysis and hyperparameter tuning

### Phase 5: RealPage Hub Experiment
- Implement central brain architecture
- Delegation mechanism for client landlords
- Final experiment: Independent vs Hub pricing comparison
- Statistical analysis and hypothesis testing

---

## Project Structure

```
capstone/
├── README.md                    # This document
├── marl_econ_project/           # Main project code
│   ├── environment/             # PettingZoo environment
│   ├── agents/                  # RL agent implementations
│   ├── physics/                 # Tenant decision engine
│   └── analysis/                # Statistical tests and visualization
├── assignments/                 # Course deliverables
└── pyproject.toml               # Project dependencies
```

---

✨ Created with Claude Code
