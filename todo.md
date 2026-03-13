Tenant State: (N, 6) matrix

  1. INCOME (col 0)

  Init: Census renter brackets (B25118) when city is set, otherwise log-normal with hard-coded σ=0.5.

  In the decision model, income does three things:
  - Price scaling (engine.py:295): income_scale = income / 12000.0 — divides price disutility so
  higher-income tenants are less price-sensitive. The 12000 magic number is undocumented.
  - Soft burden penalty (engine.py:332-334): quadratic penalty kicks in above 30% rent-to-income,
  steepness=50.
  - Hard ceiling (engine.py:337): utility = -inf if rent > 50% of monthly income.

  Realism: The census data is solid. The dual 30%/50% affordability structure is well-grounded (HUD
  definitions). The main issue is the magic 12000.0 scaling constant — it determines the absolute
  sensitivity of the price coefficient and it's just... there, with no derivation.

  ---
  2. BRAND_PREF (col 4)

  Init: standard_normal(N) — pure N(0,1), no correlation with anything.

  In decision model (engine.py:301-310):
  quality(i,j) = 5.0 + 0.5 * brand_pref_i * landlord_quality_j
  where landlord_quality_j ~ U[-1,1] is redrawn each episode.

  Realism problems:
  - No correlation with income. In reality, high-income renters weight amenity quality much more heavily.
  A low-income tenant cares about price; a high-income tenant cares about finishes, doorman, etc. Right
  now a $20k/yr tenant and a $150k/yr tenant have the same distribution of quality sensitivity.
  - Symmetric: negative brand_pref means the tenant avoids high-quality landlords, which doesn't have a
  clear real-world analog. This is more of an "idiosyncratic taste" than a "quality preference."
  - No persistence across episodes: landlord qualities are redrawn each reset, so there's no learning
  about landlord reputation.

  ---
  3. COMMUTE_COST (col 5)

  Init: uniform(0, 1, N) — flat random, no spatial structure.

  In decision model (engine.py:321):
  switching_cost += commute_cost_i * 0.5
  It's added to every move option equally (same disutility regardless of which landlord you're moving to).

  Realism problems:
  - Not actually a commute cost. It doesn't vary by landlord — it's the same penalty for moving to
  landlord 0 as landlord 4. It's really just a per-tenant "moving hassle" heterogeneity term.
  - No spatial model at all. All landlords are equidistant from all tenants. In a real market, proximity
  to work/school is a dominant factor.
  - Magic weight 0.5 is undocumented. At the scale of the utility function (quality baseline = 5.0), 0.5 *
   U[0,1] ≈ 0-0.25 utils is pretty small.

  ---
  4. LEASE_TIMER (col 3)

  Init: Housed tenants get randint(1, 13) (staggered 1-12 months). Homeless get 1 (shop immediately).

  In decision model: Tenants only shop when LEASE_TIMER <= 0. After choosing, housed tenants get exactly
  lease_term_months (default 12). Homeless always get 1.

  Realism: The staggering is correct — prevents artificial synchronized mass-migration. But all leases are
   identical length, no month-to-month tenants, no seasonal variation.

  ---
  5. CURRENT_RENT (col 1) & LANDLORD_ID (col 2)

  Init: Affordable tenants (income * 0.50/12 >= initial_rent) are randomly assigned to landlords with
  capacity checks via a Python loop. (+/-) initial price noise. Unaffordable tenants start
  homeless (ID=-1, rent=0).

  Realism problems:
  - Initial rent dispersion is random
  enormous rent variation even within a single city.
  - Random landlord assignment ignores price. Since all landlords charge the same initial price, this is
  fine at t=0, but it means there's no initial sorting by quality/preference.

  ---
  The Decision Model Summary

  For a tenant shopping at landlord j:

  U_move(i,j)  = quality(i,j) - β·price_j/scale_i - switching_cost(i) - burden(i,j)
  U_stay(i,j)  = quality(i,j) - β·renewal_j/scale_i + 0.3 - burden(i,j)
  U_exit(i)    = -2.0 - β·800/scale_i

  Choice via softmax: P(j|i) ∝ exp(U(i,j)/τ)

  This is a solid McFadden conditional logit. The structure is well-grounded. The main realism gaps are in
   the feature distributions, not the model form:

  ┌────────────────────┬───────────────┬────────────┬─────────────────────────────────────────┐
  │      Feature       │ Distribution  │ Realistic? │                  Issue                  │
  ├────────────────────┼───────────────┼────────────┼─────────────────────────────────────────┤
  │ Income             │ Census B25118 │ Yes        │ Best feature in the model               │
  ├────────────────────┼───────────────┼────────────┼─────────────────────────────────────────┤
  │ Brand pref         │ N(0,1)        │ Partial    │ No income correlation                   │
  ├────────────────────┼───────────────┼────────────┼─────────────────────────────────────────┤
  │ Commute cost       │ U(0,1)        │ No         │ Not landlord-specific, no spatial model │
  ├────────────────────┼───────────────┼────────────┼─────────────────────────────────────────┤
  │ Lease timer        │ U{1..12}      │ Yes        │ Good staggering                         │
  ├────────────────────┼───────────────┼────────────┼─────────────────────────────────────────┤
  │ Initial rent       │ Constant      │ No         │ Zero dispersion                         │
  ├────────────────────┼───────────────┼────────────┼─────────────────────────────────────────┤
  │ Initial assignment │ Random        │ Partial    │ No preference-based sorting             │
  └────────────────────┴───────────────┴────────────┴─────────────────────────────────────────┘

  The biggest structural gap is commute_cost being landlord-independent. It's labeled as a location
  preference but acts as a per-tenant moving friction. If you wanted more realism there, you'd need an (N,
   L) distance matrix — but that would significantly complicate the vectorized hot path. For studying
  algorithmic pricing coordination (the actual research question), this simplification is probably fine
  since it doesn't systematically bias the Hub vs. IPPO comparison.