"""
SimulationConfig - Central configuration for all tunable simulation parameters.

The PhysicsEngine and agents read from this config at runtime. Also provides
shared CLI arg helpers so train_ippo.py and collect_data.py stay in sync.
"""

import argparse
from dataclasses import dataclass, field
from math import ceil, log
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
    avg_yearly_income: float = 65_000.0
    initial_rent: float = 1_000.0
    marginal_cost: float = 350.0        # Landlord cost per unit per month
    moving_cost: float = 1_500.0        # Base switching cost in dollars
    affordability_ratio: float = 0.50   # Hard ceiling on rent-to-income ratio (monthly)
    lease_term_months: int = 12         # Standard lease duration

    # Tenant decision model (McFadden conditional logit parameters)
    price_sensitivity: float = 0.05     # β coefficient on price/income_scale (lower = more inelastic)
    outside_option_quality: float = -2.0  # Non-financial utility of homelessness (negative = bad)
    outside_option_cost: float = 800.0    # Monthly dollar cost of outside option (shelter, etc.)
    incumbency_bonus: float = 0.3       # Extra utility for renewing at current landlord (status quo bias)
    soft_affordability_threshold: float = 0.30  # Burden ratio where quadratic penalty starts
    burden_steepness: float = 50.0      # Quadratic penalty coefficient above soft threshold
    brand_pref_weight: float = 0.5      # Weight on brand_pref * landlord_quality interaction

    # Supply structure
    excess_supply_ratio: float = 0.05   # Total units = tenants * (1 + ratio)

    # Agent behavior
    target_vacancy_rate: float = 0.07   # OccupancyRuleAgent target
    logit_temperature: float = 1.0      # Higher = more random tenant choice
    quality_baseline: float = 5.0       # Base quality of stable housing vs homelessness

    # Agent configuration
    agent_type: str = "OccupancyRuleAgent"  # "OccupancyRuleAgent", "RLAgent", "RandomAgent"
    rl_model_path: str = ""                 # Path to trained SB3 model (.zip)

    # Hub-and-Spoke parameters
    hub_reward_variant: str = "linear"       # "linear", "power_law", "compliance_bonus", "profit_delta"
    hub_reward_alpha: float = 1.5            # Exponent for power-law reward variant
    hub_compliance_threshold: float = 0.5    # Min compliance rate for bonus variant
    hub_compliance_beta: float = 0.5         # Bonus magnitude for compliance bonus variant
    hub_info_advantage: bool = True           # Treatment landlords lose market stats; hub rec is their only market intel
    landlord_compliance_bonus: float = 0.0    # Added to landlord reward × compliance_score (0 = off)

    # Price bounds
    price_floor: float = 500.0         # Minimum price landlords can charge
    price_ceiling: float = 5000.0      # Maximum price landlords can charge

    # Price initialization
    initial_price_noise: float = 0.10  # ±fraction around initial_rent on reset (per-landlord dispersion)
    initial_rent_spread: float = 0.50  # ±fraction for per-episode rent randomization (domain randomization)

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
    def price_norm(self) -> float:
        """Normalization constant for log-price observations: log(price_ceiling).

        With log-price normalization, obs = log(price) / log(price_ceiling),
        mapping any price in [1, price_ceiling] to [0, 1]. Scale-invariant
        since actions are multiplicative (±%). Constant across episodes
        regardless of initial_rent sampling.
        """
        return log(self.price_ceiling)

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
# Shared CLI arg helpers (used by train_ippo.py and collect_data.py)
# ---------------------------------------------------------------------------

_DEFAULTS = SimulationConfig()


# REVIEW(zen): Triple manual sync required: (1) dataclass fields, (2) add_simulation_args flags,
# (3) sim_config_from_args mapping. Every new field must be added in all 3 places.
# Consider auto-generating CLI args from dataclass fields (e.g., simple-parsing or dacite).
def add_simulation_args(parser: argparse.ArgumentParser) -> None:
    """Add all SimulationConfig-related CLI flags to a parser.

    Both training and data-collection scripts call this so their shared
    flags stay in sync. Script-specific flags are added separately.
    """
    d = _DEFAULTS

    # Market structure
    parser.add_argument(
        "--num-landlords", type=int, default=d.num_landlords,
        help=f"Number of landlord agents (default: {d.num_landlords})",
    )
    parser.add_argument(
        "--num-tenants", type=int, default=d.num_tenants,
        help=f"Number of tenants (default: {d.num_tenants})",
    )
    parser.add_argument(
        "--num-steps", type=int, default=d.num_steps,
        help=f"Episode / simulation length in months (default: {d.num_steps})",
    )
    parser.add_argument(
        "--seed", type=int, default=d.seed,
        help=f"Random seed (default: {d.seed})",
    )

    # Economic parameters
    parser.add_argument(
        "--avg-income", type=float, default=d.avg_yearly_income,
        help=f"Average yearly tenant income (default: {d.avg_yearly_income:.0f})",
    )
    parser.add_argument(
        "--initial-rent", type=float, default=d.initial_rent,
        help=f"Starting rent for all landlords $/mo (default: {d.initial_rent:.0f})",
    )
    parser.add_argument(
        "--marginal-cost", type=float, default=d.marginal_cost,
        help=f"Landlord cost per unit per month (default: {d.marginal_cost:.0f})",
    )
    parser.add_argument(
        "--moving-cost", type=float, default=d.moving_cost,
        help=f"Tenant switching cost in dollars (default: {d.moving_cost:.0f})",
    )
    parser.add_argument(
        "--affordability-ratio", type=float, default=d.affordability_ratio,
        help=f"Max rent-to-income ratio (default: {d.affordability_ratio})",
    )
    parser.add_argument(
        "--logit-temperature", type=float, default=d.logit_temperature,
        help=f"Tenant choice randomness; higher = more random (default: {d.logit_temperature})",
    )
    parser.add_argument(
        "--quality-baseline", type=float, default=d.quality_baseline,
        help=f"Base quality for all landlords (default: {d.quality_baseline})",
    )
    parser.add_argument(
        "--lease-term", type=int, default=d.lease_term_months,
        help=f"Lease term in months (default: {d.lease_term_months})",
    )
    parser.add_argument(
        "--excess-supply", type=float, default=d.excess_supply_ratio,
        help=f"Excess supply ratio: total units = tenants * (1 + ratio) (default: {d.excess_supply_ratio})",
    )

    parser.add_argument(
        "--initial-price-noise", type=float, default=d.initial_price_noise,
        help=f"±fraction around initial_rent for per-landlord dispersion (default: {d.initial_price_noise})",
    )
    parser.add_argument(
        "--initial-rent-spread", type=float, default=d.initial_rent_spread,
        help=f"±fraction for per-episode rent randomization; 0 = deterministic (default: {d.initial_rent_spread})",
    )

    # Tenant decision model parameters
    parser.add_argument(
        "--price-sensitivity", type=float, default=d.price_sensitivity,
        help=f"Beta coefficient on price/income (default: {d.price_sensitivity})",
    )
    parser.add_argument(
        "--outside-option-quality", type=float, default=d.outside_option_quality,
        help=f"Non-financial utility of homelessness (default: {d.outside_option_quality})",
    )
    parser.add_argument(
        "--outside-option-cost", type=float, default=d.outside_option_cost,
        help=f"Monthly dollar cost of outside option (default: {d.outside_option_cost})",
    )
    parser.add_argument(
        "--incumbency-bonus", type=float, default=d.incumbency_bonus,
        help=f"Extra utility for staying at current landlord (default: {d.incumbency_bonus})",
    )
    parser.add_argument(
        "--soft-affordability-threshold", type=float, default=d.soft_affordability_threshold,
        help=f"Burden ratio where penalty starts (default: {d.soft_affordability_threshold})",
    )
    parser.add_argument(
        "--burden-steepness", type=float, default=d.burden_steepness,
        help=f"Quadratic penalty coefficient (default: {d.burden_steepness})",
    )
    parser.add_argument(
        "--brand-pref-weight", type=float, default=d.brand_pref_weight,
        help=f"Weight on brand preference interaction (default: {d.brand_pref_weight})",
    )

    # Hub-and-Spoke parameters
    parser.add_argument(
        "--hub-reward-variant", type=str, default=d.hub_reward_variant,
        choices=["linear", "power_law", "compliance_bonus", "profit_delta"],
        help=f"Hub reward function variant (default: {d.hub_reward_variant})",
    )
    parser.add_argument(
        "--hub-reward-alpha", type=float, default=d.hub_reward_alpha,
        help=f"Exponent for power-law hub reward (default: {d.hub_reward_alpha})",
    )
    parser.add_argument(
        "--hub-compliance-threshold", type=float, default=d.hub_compliance_threshold,
        help=f"Min compliance rate for bonus variant (default: {d.hub_compliance_threshold})",
    )
    parser.add_argument(
        "--hub-compliance-beta", type=float, default=d.hub_compliance_beta,
        help=f"Bonus magnitude for compliance bonus variant (default: {d.hub_compliance_beta})",
    )


def sim_config_from_args(args: argparse.Namespace) -> SimulationConfig:
    """Build a SimulationConfig from parsed CLI args (shared flags only)."""
    return SimulationConfig(
        num_landlords=args.num_landlords,
        num_tenants=args.num_tenants,
        num_steps=args.num_steps,
        seed=args.seed,
        avg_yearly_income=args.avg_income,
        initial_rent=args.initial_rent,
        marginal_cost=args.marginal_cost,
        moving_cost=args.moving_cost,
        affordability_ratio=args.affordability_ratio,
        logit_temperature=args.logit_temperature,
        quality_baseline=args.quality_baseline,
        lease_term_months=args.lease_term,
        excess_supply_ratio=args.excess_supply,
        initial_price_noise=args.initial_price_noise,
        initial_rent_spread=args.initial_rent_spread,
        price_sensitivity=args.price_sensitivity,
        outside_option_quality=args.outside_option_quality,
        outside_option_cost=args.outside_option_cost,
        incumbency_bonus=args.incumbency_bonus,
        soft_affordability_threshold=args.soft_affordability_threshold,
        burden_steepness=args.burden_steepness,
        brand_pref_weight=args.brand_pref_weight,
        hub_reward_variant=args.hub_reward_variant,
        hub_reward_alpha=args.hub_reward_alpha,
        hub_compliance_threshold=args.hub_compliance_threshold,
        hub_compliance_beta=args.hub_compliance_beta,
    )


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


# ---------------------------------------------------------------------------
# Dict-based config builder (used by simulate.py, sweep_single.py)
# ---------------------------------------------------------------------------

_SIM_CONFIG_FIELDS = {f.name for f in SimulationConfig.__dataclass_fields__.values()}


def configs_from_dict(config: dict) -> tuple[SimulationConfig, TrainingConfig, TrainingConfig]:
    """Build SimulationConfig + two TrainingConfigs from a flat config dict.

    Any key matching a SimulationConfig field is passed through; unrecognized
    keys are silently ignored (they belong to training or sweep config).

    Returns:
        (sim_config, control_train_config, treatment_train_config)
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

    control_train_config = TrainingConfig(
        episodes=config.get("control_episodes", 500),
        learning_rate=config.get("control_lr", 3e-4),
        batch_size=config.get("control_batch_size", 64),
    )

    # Landlord episodes for treatment: steps / (num_steps * num_landlords)
    landlord_steps = config.get("landlord_steps", 100_000)
    treatment_episodes = max(
        1,
        landlord_steps // (config.get("num_steps", 120) * config.get("num_landlords", 5)),
    )
    treatment_train_config = TrainingConfig(
        episodes=treatment_episodes,
        learning_rate=config.get("treatment_lr", 3e-4),
        batch_size=config.get("treatment_batch_size", 2048),
    )

    return sim_config, control_train_config, treatment_train_config
