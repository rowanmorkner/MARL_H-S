# Paper Roadmap: Market Structure and Algorithmic Pricing Equilibria

**Working title**: "Market Structure and Algorithmic Pricing: How Competition and Frictions Shape Reinforcement Learning Equilibria in Rental Housing"

**First draft deadline**: 2026-04-02  
**Final paper deadline**: 2026-04-30  
**Format**: Quarto → PDF, APA citations, ~16–20 pages + figures/tables

---

## Research Questions

1. Do independent PPO landlord agents learn supra-competitive pricing relative to a rule-based competitive baseline?
2. How does market concentration (number of landlords) affect equilibrium pricing?
3. How do housing market frictions (moving costs, lease terms, supply elasticity, price sensitivity) mediate the relationship between competition and pricing?

---

## Paper Structure

| Section | Target pages | Status |
|---------|-------------|--------|
| Abstract | 0.5 | TODO |
| 1. Introduction | 2 | TODO |
| 2. Literature Review | 3 | TODO |
| 3. Model | 3–4 | TODO |
| 4. Experimental Design | 2 | TODO |
| 5. Results | 4–5 | TODO |
| 6. Discussion | 2–3 | TODO |
| 7. Conclusion | 1 | TODO |
| References | ~2 | TODO |

---

## Task Checklist

### Phase 1: Foundation (Day 1 — parallel work)

- [ ] **1.1 Literature review research** — Search for and summarize relevant papers on:
  - Algorithmic collusion (Calvano 2020, Assad 2024, Banchio & Skrzypacz 2022)
  - MARL in economic simulation
  - Computational housing market models
  - RealPage/DOJ antitrust context
  - PPO vs Q-learning in pricing games

- [ ] **1.2 Data analysis — descriptive statistics**
  - Summary stats table (IPPO vs baseline, by N)
  - Price distributions by condition × N
  - Price trajectories over time (convergence plots)
  - Markup (Lerner index) comparisons

- [ ] **1.3 Data analysis — regressions**
  - Main spec: `log(price) ~ log(N) + controls + landlord FE`, clustered SEs at experiment level
  - Interaction model: `log(price) ~ condition × log(N) + controls`
  - Friction interactions: how moving_cost, lease_term, ESR, price_sensitivity moderate the N effect
  - Robustness: exclude high-CV configs (MC=500)

- [ ] **1.4 Data analysis — figures**
  - Fig 1: IPPO vs baseline mean price by N (bar or line plot)
  - Fig 2: Price distributions by condition (density/violin)
  - Fig 3: Price convergence over time by N
  - Fig 4: Coefficient plot from main regression
  - Fig 5: Interaction effects (friction × N on price)
  - Fig 6: Markup/Lerner index by condition × N
  - Fig 7: Occupancy/vacancy by condition × N
  - Fig 8: Seed variance visualization

### Phase 2: Writing (Day 1–2)

- [ ] **2.1 Write model description** — Physics engine, tenant decision model, PPO setup
- [ ] **2.2 Write experimental design** — Parameter sweep, baseline comparison, seed strategy
- [ ] **2.3 Write results section** — Guided by analysis output
- [ ] **2.4 Write introduction** — Algorithmic pricing controversy, RQ framing
- [ ] **2.5 Write literature review** — Based on research agent output
- [ ] **2.6 Write discussion** — Policy implications, limitations
- [ ] **2.7 Write conclusion and abstract**
- [ ] **2.8 Assemble Quarto document** — Integrate all sections, figures, tables

### Phase 3: Polish (for final deadline)

- [ ] Additional robustness checks
- [ ] Calvano-style deviation experiments (if time)
- [ ] Cross-training experiments (if time)
- [ ] Peer review revisions
- [ ] Final formatting and submission

---

## Key Data Facts

- **Sweep**: 4 × 3⁵ × 3 seeds = 2,916 runs
- **Grid**: N ∈ {2, 5, 10, 20}, MC ∈ {200, 350, 500}, moving_cost ∈ {250, 750, 1500}, lease ∈ {1, 6, 12}, ESR ∈ {0.02, 0.05, 0.10}, price_sens ∈ {0.01, 0.02, 0.04}
- **Panel**: 64.7M rows (landlord-month), conditions: `control` (IPPO) + `baseline` (OccupancyRuleAgent)
- **Preliminary finding**: IPPO mean price $5,091 vs baseline $709; IPPO N=2 → $8,724 declining to N=20 → $3,772
- **Seed robustness**: eval-seed CV ~0.007, training-seed CV ~0.071; MC=500 configs highly unstable (CV > 1.5)
- **DB path**: `results/sweep_20260327_233247/sweep.duckdb`
