# Research Direction Assessment

## Current Project State

This project is a multi-agent reinforcement learning (MARL) simulation of a competitive rental housing market. Landlord agents learn pricing strategies via PPO while heterogeneous tenants make housing decisions through a McFadden conditional logit model. The project studies whether a centralized "Hub" (modeling RealPage-style algorithmic pricing) affects market outcomes when coordinating landlord prices.

### What Works

- **Physics engine**: Vectorized tenant simulation with empirically calibrated income distributions (Census PUMS), nested logit choice, lease timers, commute costs, switching costs, and affordability constraints. Stable and well-tested (190 tests).
- **IPPO control group**: N independent PPO landlords learning simultaneously in a PettingZoo ParallelEnv. Training converges reliably and produces stable pricing behavior.
- **Data pipeline**: DuckDB storage, paired evaluation, R analysis scripts with publication-quality figures and regression tables.
- **Calibration**: Census-based Sacramento income distributions, empirical affordability thresholds, realistic market parameters.

### What Does Not Work

- **Two-level hub training**: The alternating optimization loop (freeze hub → train landlords → freeze landlords → train hub) has not produced convergence in any recent run. All 9 completed runs in the latest 15-seed sweep report `converged: false`.
- **Seed variance**: Control eval rewards range from 6,407 to 16,871 across seeds (2.6x spread). Treatment results are similarly inconsistent. When the only variable is the random seed, results should not vary this much.
- **Compliance metric**: Binary compliance (landlord exactly matches hub recommendation) sits at ~20% baseline by chance with 5 discrete actions, but rises to ~80% once the hub learns to predict what landlords already do. The metric cannot distinguish "landlords following the hub" from "hub learned to predict landlords."
- **Hub reward signal**: With `landlord_compliance_bonus=0.0`, landlords have no incentive to follow the hub. The hub's recommendations do not affect the market. The hub reward (total profit) does not create a gradient toward useful recommendations because the hub's actions have no causal effect on outcomes.
- **Treatment effect direction**: Recent runs consistently show treatment prices at or below control. This is likely because alternating optimization degrades the warm-started landlord policy rather than improving it.



---

## The Core Problem

The two-level hub-spoke architecture introduces multiple layers of ML engineering complexity between the research question and the results:

1. **Alternating optimization** is inherently fragile. Each side trains against a stale opponent. Small differences in early-epoch dynamics compound across the training loop, producing high variance across seeds.

2. **The compliance mechanism is circular.** The hub needs landlords to comply to learn good recommendations. Landlords need a reason to comply. Without a compliance bonus, neither side has a reason to change behavior. With a compliance bonus, the result is **partially engineered rather than emergent**.

3. **Observation space asymmetry** between control and treatment makes direct comparison difficult. Treatment landlords either lose market information (4-dim obs) or gain an extra dimension (6-dim obs), both of which change the learning problem in ways that confound the treatment effect.

4. **It is difficult to separate training artifacts from economic results.** When treatment prices are lower than control, is that because algorithmic coordination fails to raise prices (an economic finding), or because alternating optimization degraded the landlord policy (an engineering artifact)?

---

## The Pivot Option: Calvano-Style Independent Agent Collusion

Calvano et al. (2020, AER) showed that independent Q-learning agents in a simple Bertrand oligopoly learn supra-competitive pricing (tacit collusion) without any communication or coordination mechanism. Their setup:

- 2-4 symmetric firms, tabular Q-learning, simultaneous learning
- Logit demand, discrete price grid, one-period memory
- Benchmark: analytical Nash equilibrium
- Detection: profit index (how far above Nash, how close to monopoly) + forced deviation experiments (does punishment follow?)
- 1,000 independent sessions per configuration for statistical power

### What a PPO Replication Would Look Like

The existing IPPO control group is already close to this design. N independent PPO agents learn to price simultaneously in a shared market. The research question becomes: **Do PPO agents learn tacit collusion in a housing market with realistic frictions?**

**Advantages of this approach:**
- No hub, no alternating optimization, no compliance mechanics
- Simultaneous training avoids non-stationarity issues
- Results are directly comparable to Calvano's Q-learning findings
- The contribution is clear: extend Calvano from Q-learning to PPO, from frictionless Bertrand to a housing market with leases, switching costs, heterogeneous tenants, and capacity constraints
- The existing physics engine, tenant model, and evaluation pipeline are reusable
- The literature is actively contested on whether PPO learns collusion (some papers say yes, others say no)

**What would need to change:**
- Drop the hub-spoke environment, training loop, and evaluation comparison
- Establish a competitive benchmark (analytical Nash equilibrium for the simplified case, or the OccupancyRuleAgent as a heuristic competitive baseline)
- Implement Calvano's detection methodology: profit index relative to Nash/monopoly, forced deviation experiments to test for punishment strategies
- Run at multiple N values (2, 5, 10, 20) to test how market structure affects collusion
- Run at multiple friction levels (vary switching costs, lease terms, supply tightness) to test whether housing frictions facilitate or impede collusion

### What Would Be Lost

- The hub-spoke architecture and all associated training infrastructure
- The direct modeling of a RealPage-style coordinator
- The control vs. treatment experimental design
- The compliance and hub reward analysis

### What Would Be Gained

- Clean separation between economic results and ML artifacts
- Direct comparability with the Calvano literature
- A clearer contribution to economics (housing market frictions + modern RL) rather than a contribution to ML (alternating optimization dynamics)
- Statistical robustness: Calvano runs 1,000 sessions per config; this is feasible with IPPO (50-second training time per run) but not with two-level (78 minutes per run)

What the experiment looks like

  1. Train IPPO across a grid of configurations (you already can do this in ~50 seconds per run)
  2. Benchmark against OccupancyRuleAgent — your competitive baseline already exists in
  src/agents/base.py. This agent targets a vacancy rate heuristically, representing "rational competitive
  pricing"
  3. Measure: Are IPPO prices above, at, or below the competitive baseline? By how much?
  4. Sweep 2-3 dimensions: Number of landlords (5, 10, 20), and maybe one friction parameter (switching
  costs or lease terms)
  5. Run 50-100 seeds per config — feasible in a few hours at 50s/run
  6. Report distributions, not point estimates

  What you write

  - Intro: Algorithmic pricing is controversial (RealPage, DOJ case). Can RL agents learn to collude
  without communicating?
  - Model: Describe your physics engine and tenant decision model. This is the strongest part of your
  project — it's genuinely sophisticated for undergrad work.
  - Experiment: IPPO agents trained independently, compared to competitive baseline
  - Results: Price levels, profit index, whether N affects outcomes
  - Discussion: What this suggests about algorithmic pricing risk in housing. Limitations (PPO isn't
  RealPage, simulation isn't reality, etc.)

  What you drop

  - All hub infrastructure (two-level, direct, partial) — broken and out of scope
  - Calvano-style deviation experiments (nice to have but not required for a capstone)
  - The 1000-session statistical rigor (50-100 seeds is plenty)
  - Any pretense of literature contribution — frame it as "I built a simulation and here's what I found"

  What you keep

  - Physics engine, Census pipeline, tenant model — this is your crown jewel
  - IPPO training loop — works reliably
  - R analysis pipeline — already produces publication-quality figures
  - OccupancyRuleAgent as baseline
  - DuckDB evaluation pipeline

### further questions: 
- Are landlords truly indcependent currently? or do they have shared information via the their weights? 
    - should be unique independent weights for each agent. 
- What does my statistical methodology look like? 
    - A grid analysis and regression of mean price or standard dev as dependent variable? 

### Potential expiremental design
- pick one study and recreate it exactly -- "Learning Collusion in Episodic, Inventory-Constrained Markets" 
    - https://arxiv.org/abs/2410.18871
    - then add complications
- maybe could use different model types in the same simulation
    - train q-learners vs ppo in same sim 
- Train 20 heterogeneous, independent agents in 20 different sims, then make them compete with agents from other sims in eval
- train agents vs 10,20 others then eval with different numbers of agents
- Train under different market 

After running IPPO across a grid of (N, seed), your evaluation episodes produce per-landlord-per-month  
  data. You can run:                                                                                      
                                                                                                          
  log(price_it) ~ β₁·log(N) + β₂·occupancy_it + β₃·month_t + α_i + ε_it
                                                                                                          
  - β₁ answers: "Does the number of competitors affect equilibrium prices?" (the collusion question)      
  - α_i = landlord fixed effects (absorb per-landlord heterogeneity from quality draws)                   
  - Cluster standard errors at the seed level                                                             
                  
  You could also do a treatment-style regression comparing IPPO prices to OccupancyRuleAgent prices:      
                  
  log(price_it) ~ β₁·RL_agent + β₂·log(N) + β₃·(RL_agent × log(N)) + controls + ε_it                      
                                                                                                          
  Where RL_agent is a dummy for whether the market was run with PPO agen1ts vs the rule-based baseline. β₃ 
  tells you whether RL pricing diverges more from competitive in concentrated markets.                    
                                                                                                          
  Your existing R analysis pipeline (reports/analysis/03_regressions.R) already does fixed-effects        
  regressions — you'd just swap out the treatment variable. Want me to sketch this out in more detail?
