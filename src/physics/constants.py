"""
Tenant matrix column indices for the housing market physics engine.

Using named constants avoids magic numbers throughout the codebase.
All economic parameters live in SimulationConfig.
"""

# Tenant matrix column indices
INCOME: int = 0         # Annual household income (log-normal distributed)
CURRENT_RENT: int = 1   # Monthly rent currently paid
LANDLORD_ID: int = 2    # ID of current landlord (-1 = unhoused/searching)
LEASE_TIMER: int = 3    # Months remaining on lease (0 = can shop)
BRAND_PREF: int = 4     # Brand preference coefficient (normal distributed)
COMMUTE_COST: int = 5   # Location-based switching cost (0-1 scale)

NUM_TENANT_COLS: int = 6
