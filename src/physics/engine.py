"""
Physics Engine for Housing Market Simulation.

This module handles tenant initialization and decision-making logic.
All operations are fully vectorized for performance during RL training.

Design Principles:
- Zero Python loops in hot paths
- Pre-allocated arrays where possible
- In-place operations to minimize memory allocation
- Float32 for memory efficiency (sufficient precision for simulation)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Tuple, NamedTuple, TYPE_CHECKING

from .constants import (
    INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST,
    NUM_TENANT_COLS, LEASE_TERM_MONTHS, AFFORDABILITY_RATIO, SWITCHING_COST_BASE,
    INCOME_LOG_MEAN, INCOME_LOG_SIGMA, LOGIT_TEMPERATURE, QUALITY_BASELINE
)

if TYPE_CHECKING:
    from ..config import SimulationConfig


class StepResult(NamedTuple):
    """Results from a single simulation step."""
    tenants: NDArray[np.float32]      # Updated tenant matrix
    occupancy: NDArray[np.float32]    # Per-landlord occupancy rates
    revenue: NDArray[np.float32]      # Per-landlord monthly revenue
    moves: int                        # Number of tenants who switched landlords
    vacancies: int                    # Number of currently unhoused tenants


class PhysicsEngine:
    """
    Vectorized physics engine for tenant decision simulation.

    Handles tenant state management, lease mechanics, and probabilistic
    choice modeling using a logit discrete choice framework.
    """

    __slots__ = (
        'num_tenants', 'num_landlords', 'tenants', 'rng', '_initial_price',
        '_shopper_mask', '_utility_buffer', '_prob_buffer',
        '_units_per_landlord',
        # Config-driven parameters (override module constants when config provided)
        '_income_log_mean', '_income_log_sigma', '_affordability_ratio',
        '_switching_cost_base', '_logit_temperature', '_quality_baseline',
        '_lease_term_months',
    )

    def __init__(
        self,
        num_tenants: int = 1000,
        num_landlords: int = 5,
        seed: int | None = None,
        initial_price: float = 1500.0,
        config: SimulationConfig | None = None,
    ):
        """
        Initialize the physics engine.

        Two construction modes:
        1. Explicit args: PhysicsEngine(num_tenants=100, num_landlords=5, ...)
        2. Config object:  PhysicsEngine(config=my_config)

        Args:
            num_tenants: Total number of tenants in the market
            num_landlords: Number of competing landlords
            seed: Random seed for reproducibility
            initial_price: Starting rent for all tenants (default $1500)
            config: Optional SimulationConfig to override all other params
        """
        # If config provided, use its values; otherwise use explicit args
        if config is not None:
            self.num_tenants = config.num_tenants
            self.num_landlords = config.num_landlords
            self.rng = np.random.default_rng(config.seed)
            self._initial_price = config.initial_rent
            self._units_per_landlord = config.units_per_landlord
            # Config-driven economic parameters
            self._income_log_mean = config.income_log_mean
            self._income_log_sigma = config.income_log_sigma
            self._affordability_ratio = config.affordability_ratio
            self._switching_cost_base = config.moving_cost
            self._logit_temperature = config.logit_temperature
            self._quality_baseline = config.quality_baseline
            self._lease_term_months = config.lease_term_months
        else:
            self.num_tenants = num_tenants
            self.num_landlords = num_landlords
            self.rng = np.random.default_rng(seed)
            self._initial_price = initial_price
            # No excess supply in legacy mode: units == tenants / landlords
            self._units_per_landlord = max(1, num_tenants // num_landlords)
            # Fall back to module-level constants
            self._income_log_mean = INCOME_LOG_MEAN
            self._income_log_sigma = INCOME_LOG_SIGMA
            self._affordability_ratio = AFFORDABILITY_RATIO
            self._switching_cost_base = SWITCHING_COST_BASE
            self._logit_temperature = LOGIT_TEMPERATURE
            self._quality_baseline = QUALITY_BASELINE
            self._lease_term_months = LEASE_TERM_MONTHS

        # Initialize tenant matrix
        self.tenants = self._initialize_tenants()

        # Pre-allocate buffers for step computations (avoids repeated allocation)
        # Max shoppers is all tenants; we slice as needed
        self._shopper_mask = np.zeros(self.num_tenants, dtype=np.bool_)
        self._utility_buffer = np.zeros((self.num_tenants, self.num_landlords + 1), dtype=np.float32)
        self._prob_buffer = np.zeros((self.num_tenants, self.num_landlords + 1), dtype=np.float32)

    def _initialize_tenants(self) -> NDArray[np.float32]:
        """
        Initialize the tenant matrix with proper distributions.

        Returns:
            (num_tenants, 6) float32 array with tenant attributes
        """
        tenants = np.zeros((self.num_tenants, NUM_TENANT_COLS), dtype=np.float32)

        # Column 0: Income (log-normal, targeting configured mean)
        tenants[:, INCOME] = self.rng.lognormal(
            self._income_log_mean, self._income_log_sigma, self.num_tenants
        ).astype(np.float32)

        # Column 2: Landlord ID — capacity-aware random assignment
        # Shuffle tenant indices, then fill landlords up to capacity in order
        # to guarantee no landlord starts over capacity.
        tenants[:, LANDLORD_ID] = -1  # Default homeless
        max_affordable = tenants[:, INCOME] * (self._affordability_ratio / 12.0)
        can_afford = max_affordable >= self._initial_price

        affordable_indices = np.where(can_afford)[0]
        self.rng.shuffle(affordable_indices)

        # Assign tenants round-robin across landlords, respecting capacity
        cap = self._units_per_landlord
        counts = np.zeros(self.num_landlords, dtype=np.int32)
        for idx in affordable_indices:
            # Pick a random landlord that still has space
            available = np.where(counts < cap)[0]
            if len(available) == 0:
                break  # All landlords full
            ll = self.rng.choice(available)
            tenants[idx, LANDLORD_ID] = float(ll)
            counts[ll] += 1

        cannot_afford = ~can_afford
        housed = tenants[:, LANDLORD_ID] >= 0

        # Set rents: housed tenants pay initial price, others pay nothing
        tenants[housed, CURRENT_RENT] = self._initial_price
        tenants[~housed, CURRENT_RENT] = 0.0

        # Column 3: Lease timer
        # Housed tenants: staggered 1-12 months to prevent mass migration
        # Homeless tenants: timer=1 so they shop immediately
        tenants[:, LEASE_TIMER] = self.rng.integers(
            1, self._lease_term_months + 1, self.num_tenants
        ).astype(np.float32)
        tenants[~housed, LEASE_TIMER] = 1

        # Column 4: Brand preference (standard normal)
        tenants[:, BRAND_PREF] = self.rng.standard_normal(
            self.num_tenants
        ).astype(np.float32)

        # Column 5: Commute cost (uniform 0-1, represents location preference)
        tenants[:, COMMUTE_COST] = self.rng.uniform(
            0, 1, self.num_tenants
        ).astype(np.float32)

        return tenants

    def step(
        self,
        street_prices: NDArray[np.float32],
        renewal_prices: NDArray[np.float32] | None = None
    ) -> StepResult:
        """
        Execute one month of simulation.

        This is the hot path - every operation is vectorized.

        Args:
            street_prices: (num_landlords,) array of prices for new tenants
            renewal_prices: (num_landlords,) array of renewal prices.
                           If None, uses street_prices.

        Returns:
            StepResult with updated state and metrics
        """
        if renewal_prices is None:
            renewal_prices = street_prices

        # =================================================================
        # STAGE 1: Tick lease timers (vectorized decrement)
        # =================================================================
        self.tenants[:, LEASE_TIMER] -= 1.0

        # =================================================================
        # STAGE 2: Identify active shoppers (lease expired)
        # =================================================================
        np.less_equal(self.tenants[:, LEASE_TIMER], 0, out=self._shopper_mask)
        shopper_indices = np.nonzero(self._shopper_mask)[0]
        num_shoppers = len(shopper_indices)

        moves = 0

        if num_shoppers > 0:
            # Extract shopper data (contiguous slice for cache efficiency)
            shoppers = self.tenants[shopper_indices]

            # =================================================================
            # STAGE 3: Compute utilities for all landlord options
            # =================================================================
            utilities = self._compute_utilities(
                shoppers, street_prices, renewal_prices
            )

            # =================================================================
            # STAGE 4: Probabilistic choice via logit
            # =================================================================
            choices = self._logit_choice(utilities, num_shoppers)

            # =================================================================
            # STAGE 5: Update tenant states
            # =================================================================
            moves = self._apply_choices(
                shopper_indices, shoppers, choices, street_prices, renewal_prices
            )

            # =================================================================
            # STAGE 5b: Enforce capacity constraints (overflow cascade)
            # =================================================================
            self._enforce_capacity(shopper_indices, street_prices)

        # =================================================================
        # STAGE 6: Compute metrics
        # =================================================================
        occupancy, revenue, vacancies = self._compute_metrics(street_prices)

        return StepResult(
            tenants=self.tenants,
            occupancy=occupancy,
            revenue=revenue,
            moves=moves,
            vacancies=vacancies
        )

    def _compute_utilities(
        self,
        shoppers: NDArray[np.float32],
        street_prices: NDArray[np.float32],
        renewal_prices: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """
        Compute utility matrix for all shoppers across all options.

        Utility model:
        - U_stay = quality_current - renewal_price/income_scale
        - U_move = quality_new - street_price/income_scale - switching_cost

        Args:
            shoppers: (num_shoppers, 6) tenant data
            street_prices: (num_landlords,) new tenant prices
            renewal_prices: (num_landlords,) renewal prices

        Returns:
            (num_shoppers, num_landlords) utility matrix
        """
        num_shoppers = shoppers.shape[0]

        # Work buffer (reuse pre-allocated where possible, but shoppers varies)
        utilities = np.zeros((num_shoppers, self.num_landlords), dtype=np.float32)

        # Extract relevant columns (creates views, not copies)
        incomes = shoppers[:, INCOME]
        current_landlords = shoppers[:, LANDLORD_ID].astype(np.int32)
        brand_prefs = shoppers[:, BRAND_PREF]
        commute_costs = shoppers[:, COMMUTE_COST]

        # Income scaling factor (higher income = less price sensitive)
        # Normalize to annual income to keep utility scale reasonable
        income_scale = incomes / 12000.0  # Scale to ~5 for median income

        # Monthly affordability ceiling
        max_affordable = incomes * (self._affordability_ratio / 12.0)

        # =================================================================
        # Compute base utility for each landlord (broadcasting)
        # =================================================================
        # Quality: baseline + brand preference component
        # Brand pref is distributed N(0,1), we use it to create landlord preference
        # Landlord 0 gets +brand_pref, others get -brand_pref/(num_landlords-1)
        # This creates differentiated demand

        # Base quality for all landlords (broadcast: num_shoppers x num_landlords)
        quality = np.full(
            (num_shoppers, self.num_landlords), self._quality_baseline, dtype=np.float32
        )

        # Add brand differentiation: first half of landlords preferred by +pref tenants
        half = self.num_landlords // 2
        if half > 0:
            quality[:, :half] += (brand_prefs[:, np.newaxis] * 0.1)
            quality[:, half:] -= (brand_prefs[:, np.newaxis] * 0.1)

        # Price disutility (broadcast street_prices across shoppers)
        price_disutility = street_prices[np.newaxis, :] / income_scale[:, np.newaxis]

        # Switching cost (only for moves, not renewals)
        # Amortize one-time moving cost over lease term so it's comparable
        # to the monthly rent flow in price_disutility.
        switching_cost = (
            self._switching_cost_base / (self._lease_term_months * income_scale[:, np.newaxis]) +
            commute_costs[:, np.newaxis] * 0.5  # Commute cost adds 0-0.5 disutility
        )

        # Base utility for moving to any landlord
        utilities[:, :] = quality - price_disutility - switching_cost

        # =================================================================
        # Renewal option: no switching cost, use renewal price
        # Only for housed tenants — homeless (LANDLORD_ID == -1) would cause
        # negative indexing into renewal_prices/quality, corrupting the last
        # landlord's utility column.
        # =================================================================
        shopper_range = np.arange(num_shoppers)
        housed_mask = current_landlords >= 0
        housed_range = shopper_range[housed_mask]
        housed_landlords = current_landlords[housed_mask]

        renewal_price_disutility = (
            renewal_prices[housed_landlords] / income_scale[housed_mask]
        )
        renewal_quality = quality[housed_range, housed_landlords]
        renewal_utility = renewal_quality - renewal_price_disutility

        # Override the current landlord option with renewal utility (no switching cost)
        utilities[housed_range, housed_landlords] = renewal_utility

        # =================================================================
        # Affordability mask: set utility to -inf for unaffordable options
        # =================================================================
        unaffordable = street_prices[np.newaxis, :] > max_affordable[:, np.newaxis]
        utilities[unaffordable] = -np.inf

        # Renewal affordability check (housed tenants only)
        renewal_unaffordable_mask = housed_mask.copy()
        renewal_unaffordable_mask[housed_mask] &= (
            renewal_prices[housed_landlords] > max_affordable[housed_mask]
        )
        unaffordable_range = shopper_range[renewal_unaffordable_mask]
        unaffordable_landlords = current_landlords[renewal_unaffordable_mask]
        utilities[unaffordable_range, unaffordable_landlords] = -np.inf

        return utilities

    def _logit_choice(
        self,
        utilities: NDArray[np.float32],
        num_shoppers: int
    ) -> NDArray[np.int32]:
        """
        Convert utilities to probabilities and sample choices.

        Uses the numerically stable softmax trick: subtract max before exp.

        Args:
            utilities: (num_shoppers, num_landlords) utility matrix
            num_shoppers: number of active shoppers

        Returns:
            (num_shoppers,) array of chosen landlord IDs (-1 = homeless/no affordable option)
        """
        # Numerically stable softmax
        utilities_scaled = utilities / self._logit_temperature
        max_util = np.max(utilities_scaled, axis=1, keepdims=True)

        # Detect tenants with no affordable options (all utilities = -inf)
        no_affordable = np.all(np.isinf(utilities_scaled) & (utilities_scaled < 0), axis=1)

        # Handle all-inf case for softmax calculation
        max_util = np.where(np.isinf(max_util), 0, max_util)

        exp_util = np.exp(utilities_scaled - max_util)

        # Handle inf values (set exp to 0 for -inf utilities)
        exp_util = np.where(np.isinf(utilities_scaled), 0, exp_util)

        # Normalize to probabilities
        sum_exp = np.sum(exp_util, axis=1, keepdims=True)

        # Avoid division by zero (will be overwritten by -1 for homeless anyway)
        sum_exp = np.where(sum_exp == 0, 1, sum_exp)
        probs = exp_util / sum_exp

        # Sample from categorical distribution (vectorized)
        # Use cumsum trick for efficient vectorized sampling
        cumprobs = np.cumsum(probs, axis=1)
        random_vals = self.rng.uniform(0, 1, num_shoppers).astype(np.float32)

        # Find first index where cumprob > random_val
        choices = np.argmax(cumprobs >= random_vals[:, np.newaxis], axis=1).astype(np.int32)

        # Mark tenants with no affordable options as homeless (-1)
        choices[no_affordable] = -1

        return choices

    def _apply_choices(
        self,
        shopper_indices: NDArray[np.intp],
        shoppers: NDArray[np.float32],
        choices: NDArray[np.int32],
        street_prices: NDArray[np.float32],
        renewal_prices: NDArray[np.float32]
    ) -> int:
        """
        Apply tenant choices to update the tenant matrix.

        Args:
            shopper_indices: indices into self.tenants for shoppers
            shoppers: (num_shoppers, 6) current shopper data
            choices: (num_shoppers,) chosen landlord IDs (-1 = homeless)
            street_prices: (num_landlords,) new tenant prices
            renewal_prices: (num_landlords,) renewal prices

        Returns:
            Number of tenants who moved (changed landlord)
        """
        current_landlords = shoppers[:, LANDLORD_ID].astype(np.int32)

        # Separate homeless from housed tenants
        is_homeless = choices == -1
        is_housed = ~is_homeless

        # For housed tenants, identify movers vs renewers
        is_move = is_housed & (choices != current_landlords)
        moves = int(np.sum(is_move))

        # Update landlord IDs (all shoppers, including homeless = -1)
        self.tenants[shopper_indices, LANDLORD_ID] = choices.astype(np.float32)

        # Update rents for housed tenants only
        # Use np.clip to avoid negative indexing issues with choices=-1
        safe_choices = np.clip(choices, 0, self.num_landlords - 1)
        new_rents = np.where(
            is_move,
            street_prices[safe_choices],
            renewal_prices[safe_choices]
        )
        # Homeless tenants pay no rent
        new_rents = np.where(is_homeless, 0.0, new_rents)
        self.tenants[shopper_indices, CURRENT_RENT] = new_rents

        # Reset lease timers for housed tenants
        # Homeless tenants get timer=1 so they shop again next month
        new_timers = np.where(is_homeless, 1, self._lease_term_months)
        self.tenants[shopper_indices, LEASE_TIMER] = new_timers

        return moves

    def _enforce_capacity(
        self,
        shopper_indices: NDArray[np.intp],
        street_prices: NDArray[np.float32],
    ) -> None:
        """
        Post-processing capacity enforcement after tenant choices.

        Existing lease-holders (non-shoppers) keep their spots. If a landlord
        is over capacity, excess *new shoppers* are spilled to the next cheapest
        landlord with space. Only if no landlord has space does a tenant become
        homeless.

        Args:
            shopper_indices: indices of tenants who were shopping this step
            street_prices: current landlord prices (used for overflow ordering)
        """
        cap = self._units_per_landlord
        landlord_ids = self.tenants[:, LANDLORD_ID].astype(np.int32)

        # Count total tenants per landlord (housed only)
        valid = landlord_ids >= 0
        counts = np.bincount(landlord_ids[valid], minlength=self.num_landlords)

        # Find over-capacity landlords
        over_mask = counts > cap
        if not np.any(over_mask):
            return

        # Build set of shoppers for fast lookup
        shopper_set = set(shopper_indices.tolist())

        # Sort landlords by ascending price for overflow cascade
        price_order = np.argsort(street_prices)

        for ll in np.where(over_mask)[0]:
            excess = counts[ll] - cap

            # Find shoppers at this landlord (new arrivals who can be displaced)
            at_ll = np.where(landlord_ids == ll)[0]
            shoppers_at_ll = np.array([idx for idx in at_ll if idx in shopper_set])

            if len(shoppers_at_ll) == 0:
                continue

            # Randomly pick which shoppers to evict
            num_evict = min(excess, len(shoppers_at_ll))
            evict_indices = self.rng.choice(shoppers_at_ll, size=num_evict, replace=False)

            # Overflow cascade: place evicted tenants at cheapest landlord with space
            for tenant_idx in evict_indices:
                placed = False
                income = self.tenants[tenant_idx, INCOME]
                max_affordable = income * (self._affordability_ratio / 12.0)

                for alt_ll in price_order:
                    if alt_ll == ll:
                        continue
                    if counts[alt_ll] < cap and street_prices[alt_ll] <= max_affordable:
                        # Place tenant at alternative landlord
                        self.tenants[tenant_idx, LANDLORD_ID] = float(alt_ll)
                        self.tenants[tenant_idx, CURRENT_RENT] = street_prices[alt_ll]
                        self.tenants[tenant_idx, LEASE_TIMER] = self._lease_term_months
                        counts[alt_ll] += 1
                        counts[ll] -= 1
                        placed = True
                        break

                if not placed:
                    # No space anywhere — tenant becomes homeless
                    self.tenants[tenant_idx, LANDLORD_ID] = -1
                    self.tenants[tenant_idx, CURRENT_RENT] = 0.0
                    self.tenants[tenant_idx, LEASE_TIMER] = 1
                    counts[ll] -= 1

    def _compute_metrics(
        self,
        prices: NDArray[np.float32]
    ) -> Tuple[NDArray[np.float32], NDArray[np.float32], int]:
        """
        Compute per-landlord metrics.

        Args:
            prices: (num_landlords,) current prices

        Returns:
            occupancy: (num_landlords,) utilization rate (tenants / units_per_landlord)
            revenue: (num_landlords,) total rent collected
            vacancies: total number of tenants with landlord_id == -1
        """
        landlord_ids = self.tenants[:, LANDLORD_ID].astype(np.int32)
        rents = self.tenants[:, CURRENT_RENT]

        # Count tenants per landlord (vectorized bincount)
        # Note: bincount requires non-negative integers
        valid_mask = landlord_ids >= 0
        valid_landlords = landlord_ids[valid_mask]
        valid_rents = rents[valid_mask]

        # Occupancy as utilization rate: tenants / units_per_landlord (0-1, 1=full)
        counts = np.bincount(valid_landlords, minlength=self.num_landlords)
        occupancy = counts.astype(np.float32) / self._units_per_landlord

        # Revenue (sum of rents per landlord)
        revenue = np.bincount(
            valid_landlords, weights=valid_rents, minlength=self.num_landlords
        ).astype(np.float32)
        
        # Vacancies (tenants with no landlord)
        vacancies = int(np.sum(~valid_mask))

        return occupancy, revenue, vacancies

    def reset(
        self,
        seed: int | None = None,
        initial_price: float | None = None
    ) -> NDArray[np.float32]:
        """
        Reset the simulation to initial state.

        Args:
            seed: Optional new random seed
            initial_price: Optional new initial price (uses original if None)

        Returns:
            Fresh tenant matrix
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if initial_price is not None:
            self._initial_price = initial_price
        self.tenants = self._initialize_tenants()
        return self.tenants

    def get_landlord_tenants(self, landlord_id: int) -> NDArray[np.float32]:
        """
        Get all tenants belonging to a specific landlord.

        Args:
            landlord_id: ID of the landlord

        Returns:
            Subset of tenant matrix for that landlord
        """
        mask = self.tenants[:, LANDLORD_ID] == landlord_id
        return self.tenants[mask]

    def get_expiring_leases(self, landlord_id: int, within_months: int = 1) -> int:
        """
        Count leases expiring within N months for a landlord.

        Args:
            landlord_id: ID of the landlord
            within_months: Look-ahead window

        Returns:
            Count of expiring leases
        """
        mask = (
            (self.tenants[:, LANDLORD_ID] == landlord_id) &
            (self.tenants[:, LEASE_TIMER] <= within_months)
        )
        return int(np.sum(mask))
