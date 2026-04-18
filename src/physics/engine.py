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
from typing import NamedTuple

from .constants import (
    INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST,
    NUM_TENANT_COLS,
)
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
        '_income_log_mean', '_income_log_sigma', '_affordability_ratio',
        '_switching_cost_base', '_logit_temperature', '_quality_baseline',
        '_lease_term_months',
        # Tenant decision model parameters (McFadden logit extensions)
        '_price_sensitivity', '_outside_option_quality', '_outside_option_cost',
        '_incumbency_bonus', '_soft_affordability_threshold', '_burden_steepness',
        '_brand_pref_weight', '_brand_pref_income_corr', '_brand_pref_noise',
        '_commute_weight', '_nested_logit', '_nest_dissimilarity',
        '_landlord_qualities', '_landlord_locations',
        # Census-based income initialization
        '_city', '_census_filter',
        # Classic utility flag
        '_classic_utility',
    )

    def __init__(self, config: SimulationConfig):
        """
        Initialize the physics engine from a SimulationConfig.

        Args:
            config: All simulation parameters.
        """
        self.num_tenants = config.num_tenants
        self.num_landlords = config.num_landlords
        self.rng = np.random.default_rng(config.seed)
        self._initial_price = config.initial_rent
        self._units_per_landlord = config.units_per_landlord
        self._income_log_mean = config.income_log_mean
        self._income_log_sigma = config.income_log_sigma
        self._affordability_ratio = config.affordability_ratio
        self._switching_cost_base = config.moving_cost
        self._logit_temperature = config.logit_temperature
        self._quality_baseline = config.quality_baseline
        self._lease_term_months = config.lease_term_months

        # Tenant decision model parameters
        self._price_sensitivity = config.price_sensitivity
        self._outside_option_quality = config.outside_option_quality
        self._outside_option_cost = config.outside_option_cost
        self._incumbency_bonus = config.incumbency_bonus
        self._soft_affordability_threshold = config.soft_affordability_threshold
        self._burden_steepness = config.burden_steepness
        self._brand_pref_weight = config.brand_pref_weight
        self._brand_pref_income_corr = config.brand_pref_income_corr
        self._brand_pref_noise = config.brand_pref_noise
        self._commute_weight = config.commute_weight
        self._nested_logit = config.nested_logit
        self._nest_dissimilarity = config.nest_dissimilarity
        self._classic_utility = config.classic_utility
        self._city = config.city
        self._census_filter = config.census_filter

        # Per-landlord draws (re-drawn each episode for domain randomization)
        self._landlord_qualities = self.rng.uniform(
            -1, 1, self.num_landlords
        ).astype(np.float32)
        self._landlord_locations = self.rng.uniform(
            0, 1, self.num_landlords
        ).astype(np.float32)

        # Initialize tenant matrix
        self.tenants = self._initialize_tenants()

        # Pre-allocate buffers for step computations (avoids repeated allocation)
        # Max shoppers is all tenants; we slice as needed.
        # +1 column for the outside option (exit market / homelessness)
        self._shopper_mask = np.zeros(self.num_tenants, dtype=np.bool_)
        # REVIEW(perf): _utility_buffer and _prob_buffer are allocated but never used —
        # _compute_utilities() and _logit_choice() allocate fresh arrays each call.
        # Either use these buffers (slice to num_shoppers) or remove them to save memory.
        self._utility_buffer = np.zeros((self.num_tenants, self.num_landlords + 1), dtype=np.float32)
        self._prob_buffer = np.zeros((self.num_tenants, self.num_landlords + 1), dtype=np.float32)

    def _initialize_tenants(self) -> NDArray[np.float32]:
        """
        Initialize the tenant matrix with proper distributions.

        Returns:
            (num_tenants, 6) float32 array with tenant attributes
        """
        tenants = np.zeros((self.num_tenants, NUM_TENANT_COLS), dtype=np.float32)

        # Column 0: Income
        if self._city:
            from ..census import get_city_incomes
            tenants[:, INCOME] = get_city_incomes(
                self._city, self.num_tenants, self.rng,
                census_filter=self._census_filter,
            )
        else:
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

        # REVIEW(perf): Python loop over affordable_indices is O(N*L) — vectorize with
        # np.repeat + shuffle for capacity-aware assignment without per-tenant iteration.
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

        # Column 4: Brand preference (signed; magnitude income-correlated via softplus)
        # Sign = horizontal taste direction (Hotelling-style differentiation)
        # Magnitude = preference intensity (income-correlated, Bayer et al. 2007)
        incomes = tenants[:, INCOME]
        log_incomes = np.log(np.maximum(incomes, 1.0))
        log_income_mean = np.mean(log_incomes)
        log_income_std = np.std(log_incomes)
        log_income_std = max(log_income_std, 1e-6)  # avoid div-by-zero
        log_income_norm = (log_incomes - log_income_mean) / log_income_std
        z = (self._brand_pref_income_corr * log_income_norm
             + self._brand_pref_noise * self.rng.standard_normal(self.num_tenants))
        # softplus magnitude: log(1 + exp(z)), with overflow guard for large z
        magnitude = np.where(z > 20, z, np.log1p(np.exp(z)))
        direction = self.rng.choice([-1.0, 1.0], size=self.num_tenants)
        tenants[:, BRAND_PREF] = (direction * magnitude).astype(np.float32)

        # Column 5: Tenant location on [0,1] line segment.
        # Commute disutility = commute_weight * |tenant_loc - landlord_loc|,
        # computed per tenant-landlord pair in _compute_utilities().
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
            choices = self._logit_choice(utilities, num_shoppers, shoppers)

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

        # Return a read-only view (no copy) to avoid 24KB alloc per step.
        # Callers that need a snapshot must copy explicitly.
        view = self.tenants.view()
        view.flags.writeable = False
        return StepResult(
            tenants=view,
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

        Dispatches to either the classic (simplified) or full (McFadden extended)
        utility model based on the classic_utility config flag.
        """
        if self._classic_utility:
            return self._compute_utilities_classic(shoppers, street_prices, renewal_prices)
        return self._compute_utilities_full(shoppers, street_prices, renewal_prices)

    def _compute_utilities_classic(
        self,
        shoppers: NDArray[np.float32],
        street_prices: NDArray[np.float32],
        renewal_prices: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """
        Classic (simplified) utility model from early project version.

        U_move(i,j) = quality - price_j/income_scale_i - switching_cost/income_scale_i
        U_stay(i,j) = quality - renewal_j/income_scale_i  (no switching cost)

        No β scaling, no outside option, no soft burden penalty, no incumbency
        bonus, no commute model. Brand differentiation is a simple ±0.1 split
        across landlord halves. Hard affordability ceiling only.

        Returns:
            (num_shoppers, num_landlords) utility matrix (no outside option column).
        """
        num_shoppers = shoppers.shape[0]

        utilities = np.zeros((num_shoppers, self.num_landlords), dtype=np.float32)

        incomes = shoppers[:, INCOME]
        current_landlords = shoppers[:, LANDLORD_ID].astype(np.int32)
        brand_prefs = shoppers[:, BRAND_PREF]

        income_scale = np.maximum(incomes / 12000.0, 1e-9)

        # Monthly affordability ceiling
        max_affordable = incomes * (self._affordability_ratio / 12.0)

        # Quality: baseline + simple brand split across landlord halves
        quality = np.full(
            (num_shoppers, self.num_landlords), self._quality_baseline, dtype=np.float32
        )
        half = self.num_landlords // 2
        if half > 0:
            quality[:, :half] += (brand_prefs[:, np.newaxis] * 0.1)
            quality[:, half:] -= (brand_prefs[:, np.newaxis] * 0.1)

        # Price disutility (no β scaling — raw price/income_scale)
        price_disutility = street_prices[np.newaxis, :] / income_scale[:, np.newaxis]

        # Switching cost (flat, not amortized over lease)
        switching_cost = self._switching_cost_base / income_scale[:, np.newaxis]

        # Base utility for moving to any landlord
        utilities[:, :] = quality - price_disutility - switching_cost

        # Hard affordability ceiling
        hard_unaffordable = street_prices[np.newaxis, :] > max_affordable[:, np.newaxis]
        utilities[hard_unaffordable] = -np.inf

        # Renewal option: no switching cost, use renewal price
        shopper_range = np.arange(num_shoppers)
        housed_mask = current_landlords >= 0
        housed_range = shopper_range[housed_mask]
        housed_landlords = current_landlords[housed_mask]

        if np.any(housed_mask):
            renewal_price_disutility = (
                renewal_prices[housed_landlords] / income_scale[housed_mask]
            )
            renewal_quality = quality[housed_range, housed_landlords]
            renewal_utility = renewal_quality - renewal_price_disutility
            utilities[housed_range, housed_landlords] = renewal_utility

            # Hard ceiling for renewals
            renewal_hard = renewal_prices[housed_landlords] > max_affordable[housed_mask]
            if np.any(renewal_hard):
                utilities[housed_range[renewal_hard], housed_landlords[renewal_hard]] = -np.inf

        return utilities

    def _compute_utilities_full(
        self,
        shoppers: NDArray[np.float32],
        street_prices: NDArray[np.float32],
        renewal_prices: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """
        Full utility model (McFadden conditional logit with extensions):
        - U_move(i,j) = quality(i,j) - β·price_j/income_scale_i - switching_cost - burden_penalty
        - U_stay(i,j) = quality(i,j) - β·renewal_j/income_scale_i + incumbency_bonus - burden_penalty
        - U_outside(i) = outside_quality - β·outside_cost/income_scale_i

        Where β = price_sensitivity scales dollar-denominated terms relative to
        quality (fixes the ~185:1 scale mismatch in the original model).

        Args:
            shoppers: (num_shoppers, 6) tenant data
            street_prices: (num_landlords,) new tenant prices
            renewal_prices: (num_landlords,) renewal prices

        Returns:
            (num_shoppers, num_landlords + 1) utility matrix
            Last column is the outside option (exit market / homelessness).
        """
        num_shoppers = shoppers.shape[0]
        beta = self._price_sensitivity

        # +1 column for outside option
        utilities = np.zeros((num_shoppers, self.num_landlords + 1), dtype=np.float32)

        # Extract relevant columns (creates views, not copies)
        incomes = shoppers[:, INCOME]
        current_landlords = shoppers[:, LANDLORD_ID].astype(np.int32)
        brand_prefs = shoppers[:, BRAND_PREF]
        tenant_locs = shoppers[:, COMMUTE_COST]

        # Income scaling: yearly income / 12 / 1000 = monthly income in $1000s.
        # This and β (price_sensitivity) are coupled — β is calibrated assuming
        # prices are divided by this scale, so changing one requires recalibrating
        # the other. At β=0.05 and median $65k income (scale≈5.4), $1000 rent
        # produces ~9.2 utils of price disutility, comparable to quality_baseline=5.
        income_scale = np.maximum(incomes / 12000.0, 1e-9)

        # Monthly income for burden calculations
        monthly_income = np.maximum(incomes / 12.0, 1e-6)

        # =================================================================
        # Quality: baseline + brand preference × landlord quality interaction
        # Each landlord has a random quality draw; tenants with matching
        # brand_pref prefer higher-quality landlords (Rosen 1974 hedonic).
        # =================================================================
        quality = np.full(
            (num_shoppers, self.num_landlords), self._quality_baseline, dtype=np.float32
        )
        quality += self._brand_pref_weight * (
            brand_prefs[:, np.newaxis] * self._landlord_qualities[np.newaxis, :]
        )

        # =================================================================
        # Price disutility scaled by β (McFadden price coefficient)
        # At β=0.05, $1000 rent at median income → ~9.2 utils (same order as quality)
        # =================================================================
        price_disutility = beta * street_prices[np.newaxis, :] / income_scale[:, np.newaxis]

        # Switching cost: amortized financial cost of moving (one-time, spread over lease)
        switching_cost = (
            beta * self._switching_cost_base / (self._lease_term_months * income_scale[:, np.newaxis])
        )

        # Commute disutility: persistent location cost based on distance.
        # Each tenant and landlord has a location on [0,1]; closer = less disutility.
        # Creates spatial market segmentation — landlords compete most with
        # geographic neighbors, not the entire market.
        commute_disutility = self._commute_weight * np.abs(
            tenant_locs[:, np.newaxis] - self._landlord_locations[np.newaxis, :]
        )

        # Base utility for moving to any landlord
        utilities[:, :self.num_landlords] = quality - price_disutility - switching_cost - commute_disutility

        # =================================================================
        # Soft affordability penalty: quadratic cost-burden above threshold
        # (replaces the old hard -inf cutoff at 40%)
        # Tenants CAN be cost-burdened, but experience progressive disutility.
        # =================================================================
        street_burden = street_prices[np.newaxis, :] / monthly_income[:, np.newaxis]
        street_excess = np.maximum(street_burden - self._soft_affordability_threshold, 0.0)
        utilities[:, :self.num_landlords] -= self._burden_steepness * (street_excess ** 2)

        # Hard ceiling: absolute inability to pay (raised from old 40% to 50%)
        max_affordable = monthly_income * self._affordability_ratio
        hard_unaffordable = street_prices[np.newaxis, :] > max_affordable[:, np.newaxis]
        utilities[:, :self.num_landlords][hard_unaffordable] = -np.inf

        # =================================================================
        # Renewal option: no switching cost, use renewal price, add incumbency bonus
        # (Genesove & Mayer 2001, Clark & Lisowski 2017 status quo bias)
        # Only for housed tenants — homeless (LANDLORD_ID == -1) skip this.
        # =================================================================
        shopper_range = np.arange(num_shoppers)
        housed_mask = current_landlords >= 0
        housed_range = shopper_range[housed_mask]
        housed_landlords = current_landlords[housed_mask]

        if np.any(housed_mask):
            renewal_price_disutility = (
                beta * renewal_prices[housed_landlords] / income_scale[housed_mask]
            )
            renewal_quality = quality[housed_range, housed_landlords]
            renewal_commute = commute_disutility[housed_range, housed_landlords]
            renewal_utility = (
                renewal_quality - renewal_price_disutility + self._incumbency_bonus
                - renewal_commute
            )

            # Soft burden penalty on renewal price
            renewal_burden = renewal_prices[housed_landlords] / monthly_income[housed_mask]
            renewal_excess = np.maximum(renewal_burden - self._soft_affordability_threshold, 0.0)
            renewal_utility -= self._burden_steepness * (renewal_excess ** 2)

            # Override the move-to-current-landlord entry with renewal utility
            utilities[housed_range, housed_landlords] = renewal_utility

            # Hard ceiling for renewals
            renewal_hard = renewal_prices[housed_landlords] > max_affordable[housed_mask]
            if np.any(renewal_hard):
                utilities[housed_range[renewal_hard], housed_landlords[renewal_hard]] = -np.inf

        # =================================================================
        # Outside option: exit market / homelessness (Arnott 1989)
        # Creates smooth downward-sloping demand instead of binary cliff.
        # Low-income tenants exit at higher rates (correct empirically).
        # =================================================================
        utilities[:, self.num_landlords] = (
            self._outside_option_quality
            - beta * self._outside_option_cost / income_scale
        )

        return utilities

    def _logit_choice(
        self,
        utilities: NDArray[np.float32],
        num_shoppers: int,
        shoppers: NDArray[np.float32] | None = None,
    ) -> NDArray[np.int32]:
        """
        Convert utilities to probabilities and sample choices.

        Uses the numerically stable softmax trick: subtract max before exp.
        The last column (index num_landlords) is the outside option; choosing
        it is remapped to -1 (homeless).

        When nested_logit is enabled and shoppers are provided, delegates to
        _nested_logit_choice for housed tenants (stay/move nesting).

        Args:
            utilities: (num_shoppers, num_landlords + 1) utility matrix
            num_shoppers: number of active shoppers
            shoppers: (num_shoppers, 6) tenant data (needed for nested logit)

        Returns:
            (num_shoppers,) array of chosen landlord IDs (-1 = homeless/outside option)
        """
        if self._nested_logit and shoppers is not None:
            return self._nested_logit_choice(utilities, num_shoppers, shoppers)

        # Numerically stable softmax
        utilities_scaled = utilities / self._logit_temperature
        max_util = np.max(utilities_scaled, axis=1, keepdims=True)

        # Handle all-inf edge case: only -inf is expected (unaffordable options)
        max_util = np.where(np.isneginf(max_util), 0, max_util)

        exp_util = np.exp(utilities_scaled - max_util)

        # Zero out -inf utilities (unaffordable options beyond hard ceiling)
        exp_util = np.where(np.isinf(utilities_scaled), 0, exp_util)

        # Normalize to probabilities
        sum_exp = np.sum(exp_util, axis=1, keepdims=True)
        sum_exp = np.where(sum_exp == 0, 1, sum_exp)  # avoid div-by-zero
        probs = exp_util / sum_exp

        # Sample from categorical distribution via vectorized searchsorted.
        # Add row offsets so each row occupies a non-overlapping range in the
        # flattened array, enabling a single searchsorted call instead of an
        # O(shoppers * options) argmax broadcast.
        cumprobs = np.cumsum(probs, axis=1)
        cumprobs[:, -1] = 1.0  # guard against float32 rounding
        random_vals = self.rng.uniform(0, 1, num_shoppers).astype(np.float32)
        n_opts = cumprobs.shape[1]
        row_offsets = np.arange(num_shoppers, dtype=np.float32)
        flat_cum = (cumprobs + row_offsets[:, np.newaxis]).ravel()
        choices = (np.searchsorted(flat_cum, random_vals + row_offsets)
                   - row_offsets.astype(np.int32) * n_opts).astype(np.int32)

        # Remap outside option (column num_landlords) to homeless marker (-1)
        choices[choices == self.num_landlords] = -1

        return choices

    def _nested_logit_choice(
        self,
        utilities: NDArray[np.float32],
        num_shoppers: int,
        shoppers: NDArray[np.float32],
    ) -> NDArray[np.int32]:
        """
        Two-level nested logit: stay nest (renewal) vs move nest (all alternatives + exit).

        Housed tenants first decide stay/move at the nest level, then conditional
        on moving, choose among landlords + outside option. Homeless tenants use
        flat logit over all options (no stay nest).

        The dissimilarity parameter σ (nest_dissimilarity) controls within-nest
        correlation: lower σ = alternatives in the move nest are more correlated
        with each other than with the stay option, producing steeper renewal curves.
        At σ=1 this collapses to the flat logit.
        """
        tau = self._logit_temperature
        sigma = self._nest_dissimilarity
        L = self.num_landlords

        current_ll = shoppers[:, LANDLORD_ID].astype(np.int32)
        housed_mask = current_ll >= 0
        choices = np.zeros(num_shoppers, dtype=np.int32)

        # ==============================================================
        # HOMELESS TENANTS: flat logit over all L+1 options
        # ==============================================================
        homeless_idx = np.where(~housed_mask)[0]
        if len(homeless_idx) > 0:
            h_util = utilities[homeless_idx]
            scaled = h_util / tau
            max_u = np.max(scaled, axis=1, keepdims=True)
            max_u = np.where(np.isneginf(max_u), 0, max_u)
            exp_u = np.exp(scaled - max_u)
            exp_u = np.where(np.isinf(scaled), 0, exp_u)
            denom = np.sum(exp_u, axis=1, keepdims=True)
            denom = np.where(denom == 0, 1, denom)
            probs = exp_u / denom

            n_h = len(homeless_idx)
            cumprobs = np.cumsum(probs, axis=1)
            cumprobs[:, -1] = 1.0
            rand_vals = self.rng.uniform(0, 1, n_h).astype(np.float32)
            n_opts = cumprobs.shape[1]
            offsets = np.arange(n_h, dtype=np.float32)
            flat_cum = (cumprobs + offsets[:, np.newaxis]).ravel()
            h_choices = (np.searchsorted(flat_cum, rand_vals + offsets)
                         - offsets.astype(np.int32) * n_opts).astype(np.int32)
            h_choices[h_choices == L] = -1
            choices[homeless_idx] = h_choices

        # ==============================================================
        # HOUSED TENANTS: nested stay/move logit
        # ==============================================================
        housed_idx = np.where(housed_mask)[0]
        if len(housed_idx) > 0:
            h_util = utilities[housed_idx]          # (N_h, L+1)
            h_ll = current_ll[housed_idx]           # (N_h,)
            N_h = len(housed_idx)
            arange_h = np.arange(N_h)

            # --- Stay utility (the renewal column, already overwritten by _compute_utilities) ---
            V_stay = h_util[arange_h, h_ll]         # (N_h,)

            # --- Move-nest utilities: exclude current landlord (it's the renewal) ---
            move_util = h_util.copy()
            move_util[arange_h, h_ll] = -np.inf

            # --- Inclusive value of move nest: IV = σ · logsumexp(V_j / σ) ---
            move_scaled = move_util / sigma
            max_m = np.max(move_scaled, axis=1, keepdims=True)
            max_m = np.where(np.isneginf(max_m), 0, max_m)
            exp_m = np.exp(move_scaled - max_m)
            exp_m = np.where(np.isinf(move_scaled), 0, exp_m)
            sum_exp_m = np.sum(exp_m, axis=1)       # (N_h,)
            sum_exp_m_safe = np.where(sum_exp_m == 0, 1, sum_exp_m)
            IV_move = sigma * (np.log(sum_exp_m_safe) + max_m.squeeze())

            # Handle all-zero case: if no move alternative is viable, IV_move = -inf
            IV_move = np.where(sum_exp_m == 0, -np.inf, IV_move)

            # --- Top-level nest choice: P(stay) vs P(move) ---
            nest_vals = np.stack([V_stay, IV_move], axis=1) / tau  # (N_h, 2)
            max_n = np.max(nest_vals, axis=1, keepdims=True)
            max_n = np.where(np.isneginf(max_n), 0, max_n)
            exp_n = np.exp(nest_vals - max_n)
            exp_n = np.where(np.isinf(nest_vals), 0, exp_n)
            sum_n = np.sum(exp_n, axis=1, keepdims=True)
            sum_n = np.where(sum_n == 0, 1, sum_n)
            p_stay = (exp_n[:, 0] / sum_n.squeeze())  # (N_h,)

            # Sample nest: vectorized Bernoulli (stay if rand < p_stay)
            rand_nest = self.rng.uniform(0, 1, N_h).astype(np.float32)
            chose_move = rand_nest >= p_stay

            # --- Stayers: keep current landlord ---
            stayer_mask = ~chose_move
            choices[housed_idx[stayer_mask]] = h_ll[stayer_mask]

            # --- Movers: conditional choice within move nest ---
            mover_local = np.where(chose_move)[0]
            if len(mover_local) > 0:
                # P(j | move) = exp(V_j / σ) / Σ exp(V_k / σ)
                move_probs = exp_m[mover_local] / sum_exp_m_safe[mover_local, np.newaxis]
                n_movers = len(mover_local)

                cumprobs = np.cumsum(move_probs, axis=1)
                cumprobs[:, -1] = 1.0
                rand_vals = self.rng.uniform(0, 1, n_movers).astype(np.float32)
                n_opts = cumprobs.shape[1]
                offsets = np.arange(n_movers, dtype=np.float32)
                flat_cum = (cumprobs + offsets[:, np.newaxis]).ravel()
                m_choices = (np.searchsorted(flat_cum, rand_vals + offsets)
                             - offsets.astype(np.int32) * n_opts).astype(np.int32)
                m_choices[m_choices == L] = -1
                choices[housed_idx[mover_local]] = m_choices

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
        current_landlords = shoppers[:, LANDLORD_ID].astype(np.int32)  # REVIEW(perf): This int32 cast on LANDLORD_ID is done 3x per step (here, _compute_utilities, _compute_metrics). Cache once.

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

        # Vectorized: identify all shoppers at over-capacity landlords at once
        is_shopper = np.zeros(self.num_tenants, dtype=np.bool_)
        is_shopper[shopper_indices] = True

        shopper_landlords = landlord_ids.copy()
        shopper_landlords[~is_shopper] = -1  # mask non-shoppers

        # Collect all evictable shoppers across all over-capacity landlords
        over_landlords = np.where(over_mask)[0]
        # Boolean mask: is a shopper AND at an over-capacity landlord
        at_over = np.isin(shopper_landlords, over_landlords) & is_shopper
        evictable_indices = np.where(at_over)[0]

        if len(evictable_indices) == 0:
            return

        # Shuffle so eviction selection is random
        self.rng.shuffle(evictable_indices)

        # For each over-capacity landlord, determine how many to evict
        evict_quota = np.zeros(self.num_landlords, dtype=np.int32)
        evict_quota[over_landlords] = counts[over_landlords] - cap

        # Select evictees: walk shuffled list, evict until each landlord's quota met
        evict_mask = np.zeros(self.num_tenants, dtype=np.bool_)
        for idx in evictable_indices:
            ll = landlord_ids[idx]
            if evict_quota[ll] > 0:
                evict_mask[idx] = True
                evict_quota[ll] -= 1

        evict_indices = np.where(evict_mask)[0]
        if len(evict_indices) == 0:
            return

        # Sort landlords by ascending price for overflow placement
        price_order = np.argsort(street_prices)

        # Compute max affordable rent for all evictees at once
        evict_incomes = self.tenants[evict_indices, INCOME]
        max_affordable = evict_incomes * (self._affordability_ratio / 12.0)

        # Build affordability matrix: (num_evictees, num_landlords) boolean
        affordable = street_prices[np.newaxis, :] <= max_affordable[:, np.newaxis]

        # Reorder columns by price_order so we try cheapest first
        affordable_sorted = affordable[:, price_order]

        # Exclude the landlord each evictee came from
        evict_sources = landlord_ids[evict_indices]
        # Map source landlord to its position in price_order
        price_rank = np.empty(self.num_landlords, dtype=np.int32)
        price_rank[price_order] = np.arange(self.num_landlords, dtype=np.int32)
        source_ranks = price_rank[evict_sources]
        affordable_sorted[np.arange(len(evict_indices)), source_ranks] = False

        # Greedy placement: iterate evictees, place at cheapest available landlord
        # Uses counts array to track remaining capacity in real time.
        # The outer loop is over evictees (not landlords×tenants), which is
        # much smaller than the old nested loop.
        sorted_counts = counts[price_order].copy()
        for i, tidx in enumerate(evict_indices):
            placed = False
            for j in range(self.num_landlords):
                if affordable_sorted[i, j] and sorted_counts[j] < cap:
                    alt_ll = price_order[j]
                    self.tenants[tidx, LANDLORD_ID] = float(alt_ll)
                    self.tenants[tidx, CURRENT_RENT] = street_prices[alt_ll]
                    self.tenants[tidx, LEASE_TIMER] = self._lease_term_months
                    sorted_counts[j] += 1
                    counts[evict_sources[i]] -= 1
                    placed = True
                    break
            if not placed:
                self.tenants[tidx, LANDLORD_ID] = -1
                self.tenants[tidx, CURRENT_RENT] = 0.0
                self.tenants[tidx, LEASE_TIMER] = 1
                counts[evict_sources[i]] -= 1

    def _compute_metrics(
        self,
        prices: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], int]:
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
        # Re-draw per-landlord attributes for domain randomization across episodes
        self._landlord_qualities = self.rng.uniform(
            -1, 1, self.num_landlords
        ).astype(np.float32)
        self._landlord_locations = self.rng.uniform(
            0, 1, self.num_landlords
        ).astype(np.float32)
        self.tenants = self._initialize_tenants()
        return self.tenants

    def compute_elasticities(
        self,
        prices: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """
        Compute own-price elasticity for each housed tenant at their current landlord.

        Flat logit:   ε = p · (1 - P_ij) · (∂V/∂p) / τ
        Nested logit: ε = p · (1 - P_stay) · (∂V/∂p) / τ  (steeper: 2-nest vs L+1 alternatives)

        Args:
            prices: (num_landlords,) current prices (used as both street and renewal).

        Returns:
            (num_tenants,) float32 array of elasticities. Negative = elastic.
            NaN for homeless tenants.
        """
        utilities = self._compute_utilities(self.tenants, prices, prices)
        tau = self._logit_temperature

        landlord_ids = self.tenants[:, LANDLORD_ID].astype(np.int32)
        housed = landlord_ids >= 0
        elasticities = np.full(self.num_tenants, np.nan, dtype=np.float32)

        if not np.any(housed):
            return elasticities

        housed_idx = np.where(housed)[0]
        ll_ids = landlord_ids[housed]
        ll_prices = prices[ll_ids]
        N_h = len(housed_idx)

        # ∂V/∂p: base price coefficient + burden derivative (shared by both paths)
        incomes = self.tenants[housed, INCOME]
        income_scale = np.maximum(incomes / 12000.0, 1e-9)
        monthly_income = np.maximum(incomes / 12.0, 1e-6)
        beta = self._price_sensitivity
        dv_dp = -beta / income_scale
        burden = ll_prices / monthly_income
        excess = np.maximum(burden - self._soft_affordability_threshold, 0.0)
        dv_dp -= 2.0 * self._burden_steepness * excess / monthly_income

        if not self._nested_logit:
            # --- Flat logit: P_ij over all L+1 alternatives ---
            scaled = utilities / tau
            max_u = np.max(scaled, axis=1, keepdims=True)
            max_u = np.where(np.isneginf(max_u), 0, max_u)
            exp_u = np.exp(scaled - max_u)
            exp_u = np.where(np.isinf(scaled), 0, exp_u)
            denom = np.sum(exp_u, axis=1, keepdims=True)
            denom = np.where(denom == 0, 1, denom)
            probs = exp_u / denom
            p_current = probs[housed_idx, ll_ids]
        else:
            # --- Nested logit: P_stay from 2-nest model ---
            sigma = self._nest_dissimilarity
            h_util = utilities[housed_idx]
            arange_h = np.arange(N_h)

            V_stay = h_util[arange_h, ll_ids]

            move_util = h_util.copy()
            move_util[arange_h, ll_ids] = -np.inf

            move_scaled = move_util / sigma
            max_m = np.max(move_scaled, axis=1, keepdims=True)
            max_m = np.where(np.isneginf(max_m), 0, max_m)
            exp_m = np.exp(move_scaled - max_m)
            exp_m = np.where(np.isinf(move_scaled), 0, exp_m)
            sum_exp_m = np.sum(exp_m, axis=1)
            sum_exp_m_safe = np.where(sum_exp_m == 0, 1, sum_exp_m)
            IV_move = sigma * (np.log(sum_exp_m_safe) + max_m.squeeze())
            IV_move = np.where(sum_exp_m == 0, -np.inf, IV_move)

            nest_vals = np.stack([V_stay, IV_move], axis=1) / tau
            max_n = np.max(nest_vals, axis=1, keepdims=True)
            max_n = np.where(np.isneginf(max_n), 0, max_n)
            exp_n = np.exp(nest_vals - max_n)
            exp_n = np.where(np.isinf(nest_vals), 0, exp_n)
            sum_n = np.sum(exp_n, axis=1, keepdims=True)
            sum_n = np.where(sum_n == 0, 1, sum_n)
            p_current = exp_n[:, 0] / sum_n.squeeze()  # P(stay)

        elasticities[housed] = (
            ll_prices * (1.0 - p_current) * dv_dp / tau
        ).astype(np.float32)

        return elasticities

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

    def get_all_expiring_leases(self, within_months: int = 1) -> NDArray[np.int32]:
        """
        Count expiring leases for ALL landlords in a single vectorized pass.

        Returns:
            (num_landlords,) array of expiring lease counts per landlord.
        """
        mask = self.tenants[:, LEASE_TIMER] <= within_months
        ids = self.tenants[mask, LANDLORD_ID].astype(np.int32)
        valid = ids >= 0
        return np.bincount(ids[valid], minlength=self.num_landlords).astype(np.int32)
