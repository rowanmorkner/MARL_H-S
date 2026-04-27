---
title: "main_regressions.Rmd: Main Regression Analysis"
---




``` r
library(dplyr)
library(tidyr)
library(fixest)
library(knitr)



setFixest_dict(c(
  log_price   = "log(Price)",
  log_N       = "log(N Landlords)",
  log_mc      = "log(Marginal Cost)",
  log_movcost = "log(Moving Cost)",
  log_esr     = "log(ESR)",
  log_ps      = "log(Price Sensitivity)",
  is_ippo     = "IPPO (=1)",
  lerner      = "Lerner Index",
  condition   = "Condition"
))
```


# 1. Construct Regression Variables


``` r
# Add log transforms and indicators to both panels
panel <- both_panel %>%
  mutate(
    lerner    = (price - marginal_cost) / price,
    log_price = log(price),
    log_N     = log(num_landlords),
    log_mc    = log(marginal_cost),
    log_movcost = log(moving_cost),
    log_esr   = log(excess_supply_ratio),
    log_ps    = log(price_sensitivity),
    is_ippo   = as.integer(condition == "control")
  )

# Landlord-level steady-state means (collapse over timesteps)
landlord_means <- panel %>%
  group_by(experiment_id, landlord_id, condition, num_landlords,
           marginal_cost, moving_cost,
           excess_supply_ratio, price_sensitivity) %>%
  summarise(
    price        = mean(price),
    occupancy    = mean(occupancy),
    profit       = mean(profit),
    vacancy_rate = mean(vacancy_rate),
    lerner       = mean((price - first(marginal_cost)) / price),
    n_obs        = n(),
    .groups      = "drop"
  ) %>%
  mutate(
    log_price   = log(price),
    log_N       = log(num_landlords),
    log_mc      = log(marginal_cost),
    log_movcost = log(moving_cost),
    log_esr     = log(excess_supply_ratio),
    log_ps      = log(price_sensitivity),
    is_ippo     = as.integer(condition == "control")
  )

cat(sprintf("Landlord-level means: %s rows\n", format(nrow(landlord_means), big.mark = ",")))
```

```
## Landlord-level means: 2,664 rows
```


# 2. Summary Statistics

## 2.1 Overall by Condition


``` r
summary_condition <- panel %>%
  group_by(condition) %>%
  summarise(
    mean_price     = mean(price),
    sd_price       = sd(price),
    mean_occupancy = mean(occupancy),
    mean_profit    = mean(profit),
    mean_vacancy   = mean(vacancy_rate),
    mean_lerner    = mean(lerner),
    sd_lerner      = sd(lerner),
    n              = n(),
    .groups        = "drop"
  )

kable(summary_condition, digits = 3,
      caption = "Summary statistics by condition (steady state, t >= 120)")
```



Table: Summary statistics by condition (steady state, t >= 120)

|condition | mean_price| sd_price| mean_occupancy| mean_profit| mean_vacancy| mean_lerner| sd_lerner|      n|
|:---------|----------:|--------:|--------------:|-----------:|------------:|-----------:|---------:|------:|
|baseline  |    752.665|  198.764|          0.917|     69698.2|        0.044|       0.501|     0.223| 159840|
|control   |   2165.562| 2712.250|          0.787|    164217.0|        0.178|       0.653|     0.243| 159840|

## 2.2 By Condition x Number of Landlords


``` r
summary_cond_N <- panel %>%
  group_by(condition, num_landlords) %>%
  summarise(
    mean_price     = mean(price),
    sd_price       = sd(price),
    mean_occupancy = mean(occupancy),
    mean_profit    = mean(profit),
    mean_vacancy   = mean(vacancy_rate),
    mean_lerner    = mean(lerner),
    n              = n(),
    .groups        = "drop"
  )

kable(summary_cond_N, digits = 3,
      caption = "Summary statistics by condition x number of landlords")
```



Table: Summary statistics by condition x number of landlords

|condition | num_landlords| mean_price| sd_price| mean_occupancy| mean_profit| mean_vacancy| mean_lerner|     n|
|:---------|-------------:|----------:|--------:|--------------:|-----------:|------------:|-----------:|-----:|
|baseline  |             2|    685.344|  136.282|          0.919|   291384.10|        0.041|       0.468|  8640|
|baseline  |             5|    699.858|  158.138|          0.922|   122322.54|        0.038|       0.475| 21600|
|baseline  |            10|    706.598|  175.605|          0.921|    61803.86|        0.039|       0.474| 43200|
|baseline  |            20|    795.633|  213.316|          0.913|    38320.70|        0.048|       0.525| 86400|
|control   |             2|  10000.000|    0.000|          0.087|   542479.17|        0.909|       0.965|  8640|
|control   |             5|   5918.699| 2576.109|          0.345|   488046.34|        0.638|       0.929| 21600|
|control   |            10|   1395.120|  546.553|          0.862|   168878.98|        0.100|       0.693| 43200|
|control   |            20|    829.054|  241.478|          0.931|    43102.53|        0.029|       0.533| 86400|

## 2.3 Lerner Index by Key Parameters


``` r
lerner_by_N <- panel %>%
  filter(condition == "control") %>%
  group_by(num_landlords) %>%
  summarise(
    mean_lerner   = mean(lerner),
    sd_lerner     = sd(lerner),
    median_lerner = median(lerner),
    .groups = "drop"
  )

kable(lerner_by_N, digits = 4, caption = "IPPO Lerner Index by number of landlords")
```



Table: IPPO Lerner Index by number of landlords

| num_landlords| mean_lerner| sd_lerner| median_lerner|
|-------------:|-----------:|---------:|-------------:|
|             2|      0.9650|    0.0122|        0.9650|
|             5|      0.9295|    0.0445|        0.9474|
|            10|      0.6932|    0.1947|        0.7660|
|            20|      0.5335|    0.2145|        0.5635|

``` r
lerner_by_mc <- panel %>%
  filter(condition == "control") %>%
  group_by(marginal_cost) %>%
  summarise(
    mean_lerner = mean(lerner),
    sd_lerner   = sd(lerner),
    .groups = "drop"
  )

kable(lerner_by_mc, digits = 4, caption = "IPPO Lerner Index by marginal cost")
```



Table: IPPO Lerner Index by marginal cost

| marginal_cost| mean_lerner| sd_lerner|
|-------------:|-----------:|---------:|
|           200|      0.7679|    0.1951|
|           350|      0.6691|    0.1878|
|           500|      0.5234|    0.2717|


# 3. Main Regressions

## 3a. Pooled OLS: IPPO vs Baseline


``` r
reg_pooled <- feols(
  log_price ~ is_ippo * log_N + log_mc + log_movcost + log_esr + log_ps,
  data = landlord_means,
  cluster = ~experiment_id
)
summary(reg_pooled)
```

```
## OLS estimation, Dep. Var.: log_price
## Observations: 2,664
## Standard-errors: Clustered (experiment_id) 
##                Estimate Std. Error    t value   Pr(>|t|)    
## (Intercept)    3.409692   0.610944   5.581020 1.1623e-07 ***
## is_ippo        3.731100   0.106929  34.893188  < 2.2e-16 ***
## log_N          0.076645   0.012090   6.339433 2.8324e-09 ***
## log_mc         0.083154   0.051659   1.609648 1.0968e-01    
## log_movcost    0.039018   0.052069   0.749351 4.5488e-01    
## log_esr       -0.439754   0.035574 -12.361735  < 2.2e-16 ***
## log_ps        -0.188279   0.052069  -3.615920 4.1400e-04 ***
## is_ippo:log_N -1.253153   0.043266 -28.963861  < 2.2e-16 ***
## ---
## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
## RMSE: 0.271131   Adj. R2: 0.857501
```

## 3b. Within-IPPO Analysis


``` r
ippo_means <- landlord_means %>% filter(condition == "control")

reg_ippo <- feols(
  log_price ~ log_N + log_mc + log_movcost + log_esr + log_ps | landlord_id,
  data = ippo_means,
  cluster = ~experiment_id
)
summary(reg_ippo)
```

```
## OLS estimation, Dep. Var.: log_price
## Observations: 1,332
## Fixed-effects: landlord_id: 20
## Standard-errors: Clustered (experiment_id) 
##              Estimate Std. Error    t value   Pr(>|t|)    
## log_N       -1.177427   0.039421 -29.868002  < 2.2e-16 ***
## log_mc       0.166307   0.094905   1.752358 8.1856e-02 .  
## log_movcost  0.089547   0.096736   0.925675 3.5617e-01    
## log_esr     -0.410917   0.068120  -6.032235 1.3158e-08 ***
## log_ps      -0.364774   0.096736  -3.770804 2.3746e-04 ***
## ---
## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
## RMSE: 0.356336     Adj. R2: 0.835857
##                  Within R2: 0.774384
```

## 3c. Friction Interactions


``` r
# One model per friction, each interacting log(N) with a single friction term.
reg_moving <- feols(
  log_price ~ log_N * log_movcost + log_mc + log_esr + log_ps | landlord_id,
  data = ippo_means,
  cluster = ~experiment_id
)
reg_esr <- feols(
  log_price ~ log_N * log_esr + log_mc + log_movcost + log_ps | landlord_id,
  data = ippo_means,
  cluster = ~experiment_id
)
reg_ps <- feols(
  log_price ~ log_N * log_ps + log_mc + log_movcost + log_esr | landlord_id,
  data = ippo_means,
  cluster = ~experiment_id
)

# Wald (F) tests on the interaction term in each specification.
wald_moving <- wald(reg_moving, "log_N:log_movcost", print = FALSE)
wald_esr    <- wald(reg_esr,    "log_N:log_esr",     print = FALSE)
wald_ps     <- wald(reg_ps,     "log_N:log_ps",      print = FALSE)

# Combined effect of log(N) at the mean of the interacting friction.
comb_moving <- coef(reg_moving)["log_N"] + coef(reg_moving)["log_N:log_movcost"] * mean(ippo_means$log_movcost)
comb_esr    <- coef(reg_esr)["log_N"]    + coef(reg_esr)["log_N:log_esr"]        * mean(ippo_means$log_esr)
comb_ps     <- coef(reg_ps)["log_N"]     + coef(reg_ps)["log_N:log_ps"]          * mean(ippo_means$log_ps)

summary(reg_moving)
```

```
## OLS estimation, Dep. Var.: log_price
## Observations: 1,332
## Fixed-effects: landlord_id: 20
## Standard-errors: Clustered (experiment_id) 
##                    Estimate Std. Error   t value   Pr(>|t|)    
## log_N             -0.662238   0.826109 -0.801634 4.2409e-01    
## log_movcost        0.274172   0.285796  0.959326 3.3901e-01    
## log_mc             0.166307   0.094751  1.755195 8.1367e-02 .  
## log_esr           -0.410917   0.068059 -6.037623 1.2813e-08 ***
## log_ps            -0.364774   0.096657 -3.773908 2.3479e-04 ***
## log_N:log_movcost -0.073951   0.117887 -0.627303 5.3146e-01    
## ---
## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
## RMSE: 0.355942     Adj. R2: 0.836094
##                  Within R2: 0.774882
```

``` r
summary(reg_esr)
```

```
## OLS estimation, Dep. Var.: log_price
## Observations: 1,332
## Fixed-effects: landlord_id: 20
## Standard-errors: Clustered (experiment_id) 
##                Estimate Std. Error   t value   Pr(>|t|)    
## log_N         -1.406660   0.274346 -5.127322 9.3848e-07 ***
## log_esr       -0.235546   0.191518 -1.229894 2.2076e-01    
## log_mc         0.166307   0.094247  1.764583 7.9769e-02 .  
## log_movcost    0.089547   0.097000  0.923157 3.5748e-01    
## log_ps        -0.364774   0.097000 -3.760546 2.4649e-04 ***
## log_N:log_esr -0.070244   0.080128 -0.876647 3.8215e-01    
## ---
## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
## RMSE: 0.355558     Adj. R2: 0.836447
##                  Within R2: 0.775367
```

``` r
summary(reg_ps)
```

```
## OLS estimation, Dep. Var.: log_price
## Observations: 1,332
## Fixed-effects: landlord_id: 20
## Standard-errors: Clustered (experiment_id) 
##               Estimate Std. Error   t value   Pr(>|t|)    
## log_N        -0.942036   0.514150 -1.832219 6.8999e-02 .  
## log_ps       -0.502772   0.287217 -1.750496 8.2177e-02 .  
## log_mc        0.166307   0.094621  1.757614 8.0953e-02 .  
## log_movcost   0.089547   0.096424  0.928672 3.5462e-01    
## log_esr      -0.410917   0.067912 -6.050717 1.2010e-08 ***
## log_N:log_ps  0.055274   0.118153  0.467822 6.4062e-01    
## ---
## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
## RMSE: 0.356116     Adj. R2: 0.835934
##                  Within R2: 0.774662
```


# 4. Regression Tables

## 4.1 Main Table


``` r
etable(
  reg_pooled, reg_ippo,
  headers = c("Pooled OLS", "IPPO (FE)"),
  title = "Table 1: Determinants of Equilibrium Rental Prices",
  notes = c(
    "Dependent variable: log(price). Steady-state observations (t >= 120).",
    "Landlord-level means across timesteps.",
    "Standard errors clustered at experiment level."
  ),
  tex = FALSE
)
```

                                      reg_pooled            reg_ippo
                                      Pooled OLS           IPPO (FE)
Dependent Var.:                       log(Price)          log(Price)
                                                                    
Constant                       3.410*** (0.6109)                    
IPPO (=1)                      3.731*** (0.1069)                    
log(N Landlords)              0.0766*** (0.0121)  -1.177*** (0.0394)
log(Marginal Cost)               0.0832 (0.0517)    0.1663. (0.0949)
log(Moving Cost)                 0.0390 (0.0521)     0.0896 (0.0967)
log(ESR)                     -0.4398*** (0.0356) -0.4109*** (0.0681)
log(Price Sensitivity)       -0.1883*** (0.0521) -0.3648*** (0.0967)
IPPO (=1) x log(N Landlords)  -1.253*** (0.0433)                    
Fixed-Effects:               ------------------- -------------------
landlord_id                                   No                 Yes
____________________________ ___________________ ___________________
S.E.: Clustered                by: experiment_id   by: experiment_id
Observations                               2,664               1,332
R2                                       0.85788             0.83882
Within R2                                     --             0.77438
---
Signif. codes: 0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

## 4.2 Friction Interactions Table


``` r
etable(
  reg_moving, reg_esr, reg_ps,
  headers = c("Moving Cost", "Supply Ratio", "Price Sens."),
  extralines = list(
    "Wald F (interaction)" = sprintf("%.2f", c(wald_moving$stat, wald_esr$stat, wald_ps$stat)),
    "Wald p-value"         = sprintf("%.3f", c(wald_moving$p,    wald_esr$p,    wald_ps$p)),
    "Combined log(N) effect at mean" = sprintf("%.3f", c(comb_moving, comb_esr, comb_ps))
  ),
  title = "Table 2: Friction Interactions with Market Concentration",
  notes = c(
    "Dependent variable: log(price). IPPO condition only.",
    "Each column interacts log(N) with a single friction. Landlord FE included.",
    "Standard errors clustered at experiment level."
  ),
  tex = FALSE
)
```

                                                   reg_moving
                                                  Moving Cost
Dependent Var.:                                    log(Price)
                                                             
log(N Landlords)                             -0.6622 (0.8261)
log(Moving Cost)                              0.2742 (0.2858)
log(Marginal Cost)                           0.1663. (0.0948)
log(ESR)                                  -0.4109*** (0.0681)
log(Price Sensitivity)                    -0.3648*** (0.0967)
log(N Landlords) x log(Moving Cost)          -0.0740 (0.1179)
log(N Landlords) x log(ESR)                                  
log(N Landlords) x log(Price Sensitivity)                    
Wald F (interaction)                                     0.39
Wald p-value                                            0.531
Combined log(N) effect at mean                         -1.177
Fixed-Effects:                            -------------------
landlord_id                                               Yes
________________________________________  ___________________
S.E.: Clustered                             by: experiment_id
Observations                                            1,332
R2                                                    0.83917
Within R2                                             0.77488

                                                      reg_esr
                                                 Supply Ratio
Dependent Var.:                                    log(Price)
                                                             
log(N Landlords)                           -1.407*** (0.2743)
log(Moving Cost)                              0.0896 (0.0970)
log(Marginal Cost)                           0.1663. (0.0943)
log(ESR)                                     -0.2355 (0.1915)
log(Price Sensitivity)                    -0.3648*** (0.0970)
log(N Landlords) x log(Moving Cost)                          
log(N Landlords) x log(ESR)                  -0.0702 (0.0801)
log(N Landlords) x log(Price Sensitivity)                    
Wald F (interaction)                                     0.77
Wald p-value                                            0.381
Combined log(N) effect at mean                         -1.177
Fixed-Effects:                            -------------------
landlord_id                                               Yes
________________________________________  ___________________
S.E.: Clustered                             by: experiment_id
Observations                                            1,332
R2                                                    0.83952
Within R2                                             0.77537

                                                       reg_ps
                                                  Price Sens.
Dependent Var.:                                    log(Price)
                                                             
log(N Landlords)                            -0.9420. (0.5142)
log(Moving Cost)                              0.0896 (0.0964)
log(Marginal Cost)                           0.1663. (0.0946)
log(ESR)                                  -0.4109*** (0.0679)
log(Price Sensitivity)                      -0.5028. (0.2872)
log(N Landlords) x log(Moving Cost)                          
log(N Landlords) x log(ESR)                                  
log(N Landlords) x log(Price Sensitivity)     0.0553 (0.1182)
Wald F (interaction)                                     0.22
Wald p-value                                            0.640
Combined log(N) effect at mean                         -1.177
Fixed-Effects:                            -------------------
landlord_id                                               Yes
________________________________________  ___________________
S.E.: Clustered                             by: experiment_id
Observations                                            1,332
R2                                                    0.83902
Within R2                                             0.77466
---
Signif. codes: 0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1


# 5. Save Outputs


``` r
reg_list <- list(
  pooled     = reg_pooled,
  ippo_fe    = reg_ippo,
  fric_move  = reg_moving,
  fric_esr   = reg_esr,
  fric_ps    = reg_ps
)
saveRDS(reg_list, file = "main_regressions.rds")
saveRDS(summary_condition, file = "summary_by_condition.rds")
saveRDS(summary_cond_N, file = "summary_by_condition_N.rds")
saveRDS(lerner_by_N, file = "lerner_by_N.rds")
```


