# Phase 8: Robustness Checks & Extensions

## Goal
Address anticipated reviewer concerns through sensitivity analysis, mixed-market scenarios, and alternative Hub reward specifications. These strengthen the paper by showing results aren't fragile to specific design choices.

## Prerequisites
- Phases 1-6 complete (core experiment results)
- Phase 7 desirable but not blocking

---

## Tasks

### 8.1 Sensitivity Sweeps
**Effort:** Medium (mostly compute)
**Dependencies:** Phase 4

Sweep key parameters and re-run the evaluation for each:

| Parameter | Values to Test | Hypothesis |
|-----------|---------------|-----------|
| `num_landlords` | 3, 5, 10 | Higher concentration → more collusion |
| `excess_supply_ratio` | 0.0, 0.05, 0.15 | Tighter market → more collusion |
| `moving_cost` (switching cost) | 500, 1500, 3000 | Higher switching cost → more exploitation |
| `logit_temperature` | 0.5, 1.0, 2.0 | More rational tenants → less exploitable |

**For each parameter setting:**
1. Retrain Control + Treatment models
2. Run 50-episode evaluation
3. Compute β₁ and compliance rate
4. Store results for comparison

**Output:** Table of β₁ estimates across parameter settings, showing how the treatment effect varies with market structure.

Adapt existing `sweep_modal.py` infrastructure for parallel execution.

---

### 8.2 Mixed-Market Scenarios (Partial Hub Adoption)
**Effort:** Medium
**Dependencies:** Phase 4

What happens when only some landlords subscribe to the Hub?

**Scenarios:**
- 2/5 landlords subscribe (40% adoption)
- 3/5 landlords subscribe (60% adoption)
- 4/5 landlords subscribe (80% adoption)
- 5/5 landlords subscribe (100% adoption — baseline Treatment)

**Implementation:**
- `HubSpokeHousingMarketEnv` already supports per-landlord Hub recommendations
- Non-subscribers: receive no recommendation (dim 5 = 0.5 default), use Control IPPO policy
- Subscribers: receive Hub recommendation, use Treatment landlord policy
- Hub only sees data from subscribers (realistic — non-subscribers don't share data)

**Modification to HubSpokeHousingMarketEnv:**
- Accept `subscriber_ids: list[int]` parameter
- Hub observation only includes subscriber landlord data
- Hub only outputs recommendations for subscribers
- Non-subscriber observations have dim 5 = 0.5

**Analysis:**
- Price premium as a function of adoption rate
- Does partial adoption produce partial collusion, or is there a threshold?
- Do non-subscribers benefit (free-riding) or suffer?

---

### 8.3 Hub Reward Variant (Option B)
**Effort:** Small
**Dependencies:** Phase 2

Test alternative Hub reward to confirm results aren't driven by reward design:

**Option B: Compliance rate bonus**
```
hub_reward = base_linear × (1 + β × max(0, compliance_rate - τ))
```
Where τ=0.5, β=0.5.

**Option C: Multiplicative**
```
hub_reward = base_linear × compliance_rate^γ
```
Where γ=2.

**For each variant:**
1. Retrain Hub (landlords can reuse same training)
2. Run 50-episode evaluation
3. Compare β₁, compliance rate, price premium
4. If results are qualitatively similar → robustness confirmed

---

### 8.4 Attention-Based Hub (Scalability Extension)
**File:** `src/agents/hub_attention.py` (new)
**Effort:** Medium
**Dependencies:** Phase 2

Implement `HubAttentionExtractor` for the Hub's policy network (design doc §Planned Upgrade):

```python
class HubAttentionExtractor(BaseFeaturesExtractor):
    """Self-attention over landlord embeddings → permutation-equivariant Hub."""
```

**Steps:**
1. Implement the feature extractor (from design doc)
2. Add `--hub-arch mlp|attention` CLI flag to `train_two_level.py`
3. Train with attention at N=5, compare training curves to MLP
4. If attention works, try N=10 and N=20

**This is a P1 task — only pursue if time allows after core results.**

---

### 8.5 Results Comparison Table
**Effort:** Small
**Dependencies:** #8.1–#8.3

Generate a comprehensive robustness table:

```
| Specification          | β₁ Estimate | SE   | p-value | Compliance | Premium |
|------------------------|-------------|------|---------|------------|---------|
| Baseline (N=5, 5% ex)  | 142.13     | 23.4 | 0.001   | 67.3%      | 11.4%   |
| N=3 landlords          | ...         | ...  | ...     | ...        | ...     |
| N=10 landlords         | ...         | ...  | ...     | ...        | ...     |
| 0% excess supply       | ...         | ...  | ...     | ...        | ...     |
| 15% excess supply      | ...         | ...  | ...     | ...        | ...     |
| Low switching cost     | ...         | ...  | ...     | ...        | ...     |
| High switching cost    | ...         | ...  | ...     | ...        | ...     |
| Hub reward: power-law  | ...         | ...  | ...     | ...        | ...     |
| Hub reward: compliance | ...         | ...  | ...     | ...        | ...     |
| 40% adoption           | ...         | ...  | ...     | ...        | ...     |
| 60% adoption           | ...         | ...  | ...     | ...        | ...     |
| 80% adoption           | ...         | ...  | ...     | ...        | ...     |
```

Export as LaTeX table for paper.

---

## Acceptance Criteria
- [ ] At least 3 sensitivity parameters swept (2+ values each)
- [ ] Mixed-market scenario with at least 2 adoption rates tested
- [ ] At least 1 alternative Hub reward variant tested
- [ ] Results table shows β₁ estimates across all specifications
- [ ] Core finding (direction of β₁) is robust to most specifications
- [ ] Any specifications where the result doesn't hold are acknowledged and discussed

## Estimated Effort
~4-5 days (mostly compute for retraining + re-evaluation)
