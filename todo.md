1. What's your deadline? This determines how ambitious we can
   be with additional analysis.

   the deadline for the first draft is in 2 days but the final paper is due in 1 month. 
   -- lets be ambitious. 

2. What format/template does your program require? (LaTeX,
  Word, Quarto? APA, Chicago? Page/word count limits? Required
  sections like abstract, lit review, methodology, etc.?)

  lets go with quarto. apa citation, no page limit but around 16-20 is good (not including figures and tables)

  3. What discipline is this capstone for? Economics, CS,
  public policy, something interdisciplinary? This shapes the
  framing significantly — an econ paper would center the
  collusion question, a CS paper would center the MARL
  methodology.
  the capstone is for economics. there are already some good souces in the design doc and readme. and my previous lit review and stepping stone reports are in the @reports folder. however you will be pivoting to a new question (the effect of market structure parameters on RL pricing equilibria) so you may want to do some additional lit review on that specific question.

  Research Framing

  4. Which framing from your pivot doc are you going with?
  Specifically:
    - Pure "do PPO agents learn tacit collusion in housing
  markets?" (Calvano extension)
    - More descriptive "how do market structure parameters
  affect RL pricing equilibria?"
    - Or something else? The pivot doc lists several
I think the literature is pretty settled on the first question, so I think the second one is more interesting and novel. It also allows for more interesting analysis and discussion of the results. 

  experimental design options (mixing agent types,
  cross-training, etc.) — have you settled on the simplest path
   (just IPPO vs OccupancyRuleAgent baseline)?

I think the simplest path is the best for now. we can always add more experiments later if we have time and it seems interesting.

  5. What's your competitive benchmark? The pivot doc mentions
  both analytical Nash equilibrium and the OccupancyRuleAgent.
  Have you run OccupancyRuleAgent episodes, or is the current
  data only IPPO control?

  i ran both ippo and occupancy rule agent episodes. the current data includes both. however i have not done any analysis on the occupancy rule agent data yet, so that is something we can work on together. 

  Data & Analysis

  6. What's actually in your sweep database right now? I see
  sweep_20260327_233247 — is this the final data, or do you
  need more runs? What parameter grid was swept (N values,
  marginal costs, etc.)?
  the info about what parameters were swept are in the config table of the database.

  7. Your clean_data.Rmd findings are substantial (seed
  variance decomposition, the MC=500 instability). Is this the
  extent of your analysis so far, or have you done more work
  that isn't in these notebooks?
this is the extent of my analysis so far. I am basically using this to weed out configs that were too unstable to be worth analyzing further. I have not done any analysis on the occupancy rule agent data yet, so that is something we can work on together.

  8. Do you want the analysis done in R (matching your existing
   pipeline and your preference), or are you open to Python for
   anything?

    I prefer R, but I am open to Python for anything that is easier to do in Python. I am also open to doing some analysis in Python if it allows us to do something that we wouldn't be able to do in R. However, I would like to keep the majority of the analysis in R to match my existing pipeline and my preference.

  Scope

  9. How much do you want to lean on the simulation design
  itself as a contribution? Your physics engine is genuinely
  sophisticated — calibrated Census incomes, McFadden logit,
  lease frictions, etc. Do you want a significant chunk of the
  paper devoted to model description, or keep it tight?

  I want it to be clear and detailed, dont mince words on the model description. I think the sophistication of the model is one of the main contributions of the paper, so I want to make sure that it is well-described and that the reader understands the assumptions and mechanics of the model. However, I also want to make sure that we have enough space to discuss the results and their implications, so I don't want to devote too much space to the model description at the expense of the analysis and discussion.

  10. Any specific literature you've already read beyond
  Calvano et al. (2020) and the "Learning Collusion in
  Episodic, Inventory-Constrained Markets" paper you linked?
  This helps me avoid recommending things you've already seen.

  as mentioned above, there are some good sources in the design doc and readme. and my previous lit review and stepping stone reports are in the @reports folder. however you will be pivoting to a new question (the effect of market structure parameters on RL pricing equilibria) so you may want to do some additional lit review on that specific question. I have not done any lit review on that specific question yet, so that is something we can work on together.


  FINAL INSTRUCTIONS: 
  11. Create a new md file with a detailed checklist and roadmap of what needs to be done to complete the paper. This should include specific tasks, deadlines, and which agent is responsible for each task. This will help us stay organized and on track as we work on the paper.
  
  12. Start working on the paper, following the checklist and roadmap. Make sure to communicate regularly about progress, any issues that arise, and any adjustments that need to be made to the plan.
