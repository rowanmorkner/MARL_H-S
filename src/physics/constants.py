"""
Constants for the housing market physics engine.
Column indices and economic parameters are defined here for clarity and performance.
"""

import numpy as np

# =============================================================================
# TENANT MATRIX COLUMN INDICES
# Using constants avoids magic numbers and enables compiler optimizations.
# =============================================================================
INCOME: int = 0         # Annual household income (log-normal distributed)
CURRENT_RENT: int = 1   # Monthly rent currently paid
LANDLORD_ID: int = 2    # ID of current landlord (-1 = unhoused/searching)
LEASE_TIMER: int = 3    # Months remaining on lease (0 = can shop)
BRAND_PREF: int = 4     # Brand preference coefficient (normal distributed)
COMMUTE_COST: int = 5   # Location-based switching cost (0-1 scale)

NUM_TENANT_COLS: int = 6

# =============================================================================
# ECONOMIC PARAMETERS
# =============================================================================
LEASE_TERM_MONTHS: int = 12           # Standard lease duration
AFFORDABILITY_RATIO: float = 0.40     # Max rent-to-income ratio (monthly)
SWITCHING_COST_BASE: float = 1500.0   # Base moving cost in dollars
MARGINAL_COST_PER_UNIT: float = 350.0 # Landlord cost per unit per month

# Income distribution parameters (log-normal)
yearly_income: float = 65000.0  # Target mean annual income
# target_monthly_income: float = yearly_income / 12  # Target mean monthly income

INCOME_LOG_MEAN: float = np.log(yearly_income) - 0.5 * (0.5 ** 2)  # Adjust for log-normal mean
INCOME_LOG_SIGMA: float = 0.5

# Logit model temperature (higher = more random choice)
LOGIT_TEMPERATURE: float = 1.0

# Quality baseline (normalized)
QUALITY_BASELINE: float = 1.0
