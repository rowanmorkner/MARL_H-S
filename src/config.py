"""
SimulationConfig - Central configuration for all tunable simulation parameters.

The PhysicsEngine and agents read from this config at runtime. Scripts use
configs_from_dict() to build configs from plain dicts (see scripts/simulate.py).
"""

from dataclasses import dataclass, field
from math import ceil
from typing import Optional
# REVIEW(perf): numpy imported only for np.log in income_log_mean property — use math.log instead.
import numpy as np


@dataclass
class SimulationConfig:
    """All user-tunable simulation parameters in one place."""

    # Market structure
    num_tenants: int = 1000
    num_landlords: int = 5
    num_steps: int = 120  # Months of simulation

    # Economic parameters
    avg_yearly_income: float = 45_000.0
    initial_rent: float = 1_000.0
    marginal_cost: float = 350.0        # Landlord cost per unit per month
    moving_cost: float = 1_500.0        # Base switching cost in dollars
    affordability_ratio: float = 0.50   # Hard ceiling on rent-to-income ratio (monthly)
    lease_term_months: int = 12         # Standard lease duration

    # Tenant decision model (McFadden conditional logit parameters)
    price_sensitivity: float = 0.05     # β coefficient on price/income_scale (lower = more inelastic)
    outside_option_quality: float = -6.0  # Non-financial utility of homelessness (negative = bad)
    outside_option_cost: float = 800.0    # Monthly dollar cost of outside option (shelter, etc.)
    incumbency_bonus: float = 2.0       # Extra utility for renewing at current landlord (status quo bias)
    soft_affordability_threshold: float = 0.30  # Burden ratio where quadratic penalty starts
    burden_steepness: float = 50.0      # Quadratic penalty coefficient above soft threshold
    brand_pref_weight: float = 0.5      # Weight on brand_pref * landlord_quality interaction
    brand_pref_income_corr: float = 0.5  # Strength of income → quality sensitivity link
    brand_pref_noise: float = 0.3        # Residual idiosyncratic noise sigma
    commute_weight: float = 2.0          # Disutility of max commute distance (location differentiation)

    # Nested logit (stay/move nesting for steeper renewal curves)
    nested_logit: bool = False           # Use nested stay/move logit (True) or flat logit (False)
    nest_dissimilarity: float = 0.5      # σ_move: move-nest correlation (0 < σ ≤ 1; 1 = flat logit)

    # Classic utility model (simplified, matches early project version)
    # When True, uses the original utility: quality - price/income_scale - switching_cost
    # No β scaling, no outside option, no soft burden penalty, no incumbency bonus,
    # no commute model. Simpler but trains more reliably.
    classic_utility: bool = False

    # Supply structure
    excess_supply_ratio: float = 0.07   # Total units = tenants * (1 + ratio); US avg vacancy ~6.9%

    # Agent behavior
    target_vacancy_rate: float = 0.07   # OccupancyRuleAgent target
    logit_temperature: float = 1.0      # Higher = more random tenant choice
    quality_baseline: float = 5.0       # Base quality of stable housing vs homelessness

    # Agent configuration
    agent_type: str = "RLAgent"  # "OccupancyRuleAgent", "RLAgent", "RandomAgent"
    rl_model_path: str = ""                 # Path to trained SB3 model (.zip)

    # Policy architecture:
    #   "shared"      — one PPO network, all landlords share weights (RealPage analog)
    #   "independent" — N PPO networks, each landlord has its own weights
    policy_mode: str = "shared"

    # Price bounds (no longer enforced — kept as legacy fields so old configs still load)
    price_floor: float = 500.0
    price_ceiling: float = 5000.0

    # Reference price for log-price observation normalization.
    # obs = log(max(price, 1)) / log(price_norm). With the default 1000, a
    # price of $1000 maps to obs=1.0; $10k → 1.33; $1M → 2.0. Unbounded so
    # the agent keeps receiving a gradient when prices drift above the anchor,
    # preventing the obs saturation that used to let prices explode.
    price_norm: float = 1000.0

    # Per-step reward shaping term: reward = profit/reward_norm + coef*Δoccupancy.
    # Decouples learning signal from lease-expiry timing — gaining/losing a
    # tenant shows up immediately, instead of waiting 6–12 months for their
    # lease to roll over into the new price. 0.0 disables shaping.
    reward_shaping_coef: float = 0.0

    # Price initialization
    initial_price_noise: float = 0.10  # ±fraction around initial_rent on reset (per-landlord dispersion)
    initial_rent_spread: float = 0.50  # ±fraction for per-episode rent randomization (domain randomization)

    # Census-based income initialization
    # "City, ST" format (e.g. "Austin, TX"). When set, tenant incomes are
    # sampled from the city's real ACS income distribution instead of the
    # synthetic log-normal (avg_yearly_income is ignored).
    city: str = ""
    census_filter: str = "working_age"  # "working_age" | "labor_force" | "all"

    # Reproducibility
    seed: int = 42

    # --- Derived values (computed from above) ---

    @property
    def units_per_landlord(self) -> int:
        """Number of housing units each landlord owns."""
        return ceil(self.num_tenants * (1 + self.excess_supply_ratio) / self.num_landlords)

    @property
    def total_units(self) -> int:
        """Total housing units across all landlords."""
        return self.units_per_landlord * self.num_landlords

    @property
    def initial_rent_range(self) -> tuple[float, float]:
        """Log-uniform bounds for per-episode rent sampling, derived from initial_rent ± spread.

        With initial_rent=1000 and initial_rent_spread=0.50:
            range = (500, 1500) — log-uniform sampling across rent levels.
        With initial_rent_spread=0:
            range = (1000, 1000) — deterministic (useful for eval at specific rent).
        """
        lo = self.initial_rent * (1.0 - self.initial_rent_spread)
        hi = self.initial_rent * (1.0 + self.initial_rent_spread)
        return (max(lo, self.price_floor), min(hi, self.price_ceiling))

    @property
    def target_occupancy(self) -> float:
        """Agent target occupancy = 1 - vacancy rate."""
        return 1.0 - self.target_vacancy_rate

    @property
    def income_log_mean(self) -> float:
        """Log-normal mean parameter adjusted so E[X] = avg_yearly_income."""
        return float(np.log(self.avg_yearly_income) - 0.5 * (self.income_log_sigma ** 2))

    @property
    def income_log_sigma(self) -> float:
        # REVIEW(zen): Hard-coded constant disguised as a property — make a class-level constant
        # or a dataclass field with default, so it's discoverable and configurable.
        """Log-normal sigma (fixed at 0.5 for reasonable income spread)."""
        return 0.5


# ---------------------------------------------------------------------------
# TrainingConfig — PPO hyperparameters (moved here from src/training.py
# to avoid circular imports with configs_from_dict)
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """PPO training hyperparameters (separate from simulation config)."""
    episodes: int = 500
    learning_rate: float = 3e-4
    batch_size: int = 64
    n_epochs: int = 3
    gamma: float = 0.99
    net_arch: tuple[int, ...] = (64, 64)
    # PPO rollout length per update. None → use sim_config.num_steps (legacy).
    # Setting > num_steps spans multiple episodes per update, giving GAE more
    # samples per advantage estimate — valuable when per-step reward is noisy.
    rollout_steps: Optional[int] = None

    # Target gradient updates per policy. When set, overrides `episodes`:
    # the trainer back-computes how many episodes are needed so each policy
    # network sees this many PPO mini-batch gradient steps, regardless of
    # policy_mode. Independent mode needs N× more episodes than shared to
    # reach parity, which this knob handles automatically.
    gradient_updates: Optional[int] = None


# ---------------------------------------------------------------------------
# Dict-based config builder (used by simulate.py, sweep_single.py)
# ---------------------------------------------------------------------------

_SIM_CONFIG_FIELDS = {f.name for f in SimulationConfig.__dataclass_fields__.values()}


def configs_from_dict(config: dict) -> tuple[SimulationConfig, TrainingConfig]:
    """Build SimulationConfig + TrainingConfig from a flat config dict.

    Any key matching a SimulationConfig field is passed through; unrecognized
    keys are silently ignored (they belong to training or sweep config).

    Returns:
        (sim_config, train_config)
    """
    sim_kwargs = {k: v for k, v in config.items() if k in _SIM_CONFIG_FIELDS}
    # Backward compat: convert old initial_rent_range tuple to initial_rent + spread
    if "initial_rent_range" in config and "initial_rent_spread" not in config:
        lo, hi = config["initial_rent_range"]
        center = (lo + hi) / 2.0
        spread = (hi - lo) / (2.0 * center) if center > 0 else 0.0
        sim_kwargs.setdefault("initial_rent", center)
        sim_kwargs["initial_rent_spread"] = spread
    sim_config = SimulationConfig(**sim_kwargs)

    train_config = TrainingConfig(
        episodes=config.get("control_episodes", 500),
        learning_rate=config.get("control_lr", 3e-4),
        batch_size=config.get("control_batch_size", 64),
        rollout_steps=config.get("rollout_steps"),
        gradient_updates=config.get("gradient_updates"),
    )

    return sim_config, train_config
