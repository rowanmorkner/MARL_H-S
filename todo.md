This research is really clarifying. Here's my honest take:

  The Calvano-style pivot is a much stronger paper. Here's why:

  Calvano's power comes from its simplicity — simultaneous Q-learning, no hub, no alternating optimization, no warm-start issues. The result is clean:
  "algorithms learn tacit collusion without communicating." Your current architecture introduces so many ML-specific complications (alternating optimization,
  compliance mechanics, warm-start artifacts, observation space mismatches) that it's impossible to tell if your results are economic or engineering.

  The good news: you already have 80% of what you need. Your IPPO control group IS basically the Calvano setup applied to housing. N independent PPO agents
  learning to price simultaneously against heterogeneous tenants with real frictions. The question is: do they learn supra-competitive prices compared to the
  competitive equilibrium?

  A clean paper structure would be:

  1. Replicate Calvano with PPO in a simple Bertrand setting (establish that PPO can/can't collude — this is actively contested in the literature)
  2. Add housing frictions using your existing physics engine (leases, switching costs, income heterogeneity, capacity) and test if collusion survives
  3. Vary N — does collusion break down with more landlords?

  You drop the hub entirely. No alternating optimization, no compliance, no training artifacts. Your HousingMarketEnv + IPPO training loop already does this. The
   benchmark becomes an analytical competitive equilibrium or your OccupancyRuleAgent, not a control vs treatment comparison.
  
  The contribution: Calvano used Q-learning in a frictionless market. You use PPO in a market with realistic frictions. That's a legitimate step forward for the
  literature, and it's defensible economics, not ML debugging.\
  
  Great idea — reaching out to researchers directly is one of the best ways to get unstuck on a niche project like yours. Let me find some active MARL researchers and experts you could realistically contact.Okay Rowan, I dug up a solid list of real, contactable MARL researchers — ranging from the field's leading academics to more applied/community-oriented people. Given your housing simulation with PettingZoo/SB3 and the specific challenges you're hitting (reward design, generalization failures, domain randomization), here's who I'd target and how:

---

**Tier 1: Most Likely to Respond (applied focus, explicitly open to outreach)**

**Sriram Ganapathi Subramanian** — Assistant Professor, Carleton University & Vector Institute affiliate. His research focuses on MARL sample efficiency and scalability, with applied interests in finance, environment, and autonomous systems. This guy is golden for you because he explicitly invites Canadian organizations and individuals to email him for a meeting (30 min to 1 hour) and actively collaborates with industry. His dissertation was literally about learning from sub-optimal advisors in MARL — directly relevant to your Hub agent design. Contact: look him up at sriramsubramanian.com, email via his Carleton address.

**Sarra Alqahtani** — Associate Professor, Wake Forest University. She studies MARL safety, specifically how agents fail when environments change or agents are compromised — which maps directly to your generalization problem. She received an NSF CAREER award to develop standards and benchmarks for robust multi-agent systems. She's at a teaching-focused university, which often means more accessibility than an R1 giant.

**Stefano V. Albrecht** — Associate Professor, University of Edinburgh. He literally wrote *the* MARL textbook (MIT Press, free PDF at marl-book.com). He explicitly says on his website: "Feel free to contact me if you would like to discuss research ideas. I am more likely to reply if your message includes concrete ideas for research projects." That's a direct invitation. His lab works on warehouse logistics MARL, reward shaping, and credit assignment — all relevant to your project.

---

**Tier 2: Top Researchers Worth a Cold Email**

**Kaiqing Zhang** — Assistant Professor, University of Maryland. His research lies at the intersection of control theory, game theory, and reinforcement learning, especially in multi-agent and safety-critical systems. He's published on robust MARL with model uncertainty and reward function design. Email: kaiqing@umd.edu.

**Yaodong Yang** — Assistant Professor, Peking University. Prolific MARL researcher with over 200 papers and 13,000+ citations, author of the "Many-agent Reinforcement Learning" PhD thesis and the MARL game theory overview that's widely cited. He's more of a moonshot contact given he's in Beijing, but his work on policy diversity and cooperative MARL is deeply relevant.

**Matthew E. Taylor** — Professor, University of Alberta (Amii). Frequent collaborator with Sriram Subramanian on applied MARL, transfer learning in multi-agent settings, and advisor-based learning. The Alberta RL ecosystem is probably the best in the world, and Taylor is known for being approachable.

---

**Tier 3: Community Channels (often faster than cold emails)**

**Farama Foundation Discord** — PettingZoo has a public Discord server for development and community support at discord.gg/nhvKkYa6qX. Since you're building a custom PettingZoo environment, this is where the people who maintain the actual library hang out. You can get direct help on environment design, API quirks, and SB3 integration.

**r/reinforcementlearning on Reddit** — Active community where applied RL researchers and grad students frequent. Good for "here's my specific problem" posts.

**MARL-Papers GitHub repo** (github.com/LantaoYu/MARL-Papers) — Maintained list of MARL research. The maintainer Lantao Yu and contributors are active and the repo serves as a networking hub for the field.

---

**How to Maximize Your Response Rate**

Given your project, here's my advice on the actual outreach:

Keep emails to 4-5 sentences max. Lead with what you're building (MARL housing simulation, landlord pricing agents, PettingZoo/SB3), state the specific technical problem you're stuck on (generalization failure across initial rent conditions, reward function design for a Hub compliance agent), and ask one clear question. Attach nothing. Professors get hundreds of emails — the ones that get replies are short, specific, and show you've read their work.

For Albrecht specifically, reference his textbook chapter on reward shaping or credit assignment. For Sriram, mention his advisor-based MARL work and how it relates to your Hub agent concept. For Alqahtani, frame it around agent robustness under environment perturbation.

Would you want help drafting a template cold email for any of these?