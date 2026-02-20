"""
SimulationConfig - Central configuration for all tunable simulation parameters.

This replaces hardcoded constants with a config object that can be set via GUI
or programmatically. The PhysicsEngine and agents read from this config at runtime.
"""

from dataclasses import dataclass, field
from math import ceil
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
    affordability_ratio: float = 0.40   # Max rent-to-income ratio (monthly)
    lease_term_months: int = 12         # Standard lease duration

    # Supply structure
    excess_supply_ratio: float = 0.05   # Total units = tenants * (1 + ratio)

    # Agent behavior
    target_vacancy_rate: float = 0.07   # OccupancyRuleAgent target
    logit_temperature: float = 1.0      # Higher = more random tenant choice
    quality_baseline: float = 1.0       # Base quality for all landlords

    # Agent configuration
    agent_type: str = "OccupancyRuleAgent"  # "OccupancyRuleAgent", "RLAgent", "RandomAgent"
    rl_model_path: str = ""                 # Path to trained SB3 model (.zip)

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
    def target_occupancy(self) -> float:
        """Agent target occupancy = 1 - vacancy rate."""
        return 1.0 - self.target_vacancy_rate

    @property
    def income_log_mean(self) -> float:
        """Log-normal mean parameter adjusted so E[X] = avg_yearly_income."""
        return float(np.log(self.avg_yearly_income) - 0.5 * (self.income_log_sigma ** 2))

    @property
    def income_log_sigma(self) -> float:
        """Log-normal sigma (fixed at 0.5 for reasonable income spread)."""
        return 0.5
