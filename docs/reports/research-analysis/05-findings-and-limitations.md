# Findings and limitations

## Strongest findings

- The final PPO control used 35.7% less irrigation than the fixed schedule with slightly higher dry biomass across the three training seasons. The threshold rule was much harder to improve on. The control used 1.93 mm more on average and was almost tied on biomass per unit of irrigation. Its water saving over threshold occurred only in the wettest season. [PPO evaluation][control] · [Heuristic season results][heur]
- At the equal budget and across three seeds, penalties 0.3 and 0.5 saved 7.91–11.69 and 11.06–17.27 mm respectively against the matched control seed means. They retained at least 99.87% of simulated dry biomass in every matched pair. The cost was more depletion days and lower common-reference return. The 0.5 policy also used less water than threshold in all nine comparisons, while carrying a much greater mean depletion burden. [Seed and season differences][matched] · [Threshold contrasts][threshold]
- PPO learned to vary application through the season, skip many days, and increase predicted irrigation for drier fixed inputs. The observed wet-season trajectory received less late irrigation. Final schedules and fixed-input predictions still varied between training seeds with similar biomass outcomes. [Daily records][daily] · [Sensitivity][sensitivity] · [Seed policy comparisons][policy]

## Unexpected findings

- Mean sampled training return rose while deterministic return fell 7.23 points at one checkpoint transition. Stochastic evaluation compensated during that frozen policy's regression by delivering more water, with high added drainage. Irrigation productivity also looked better during the regression even though biomass and stress worsened. [Deterministic checkpoints][control] · [Sampled diagnostics][stoch]
- Gamma 0.999 reduced the control drawdown at seeds 42 and 123, then increased it from 0.54 to 13.93 at seed 456. Four resumed runs showed that stable aggregate returns or biomass can coexist with changing daily actions. [Seed drawdowns][learning] · [Continuation stability][windows]
- The excessive irrigation diagnostic showed zero depletion days and the lowest biomass. Its mean 97 days beyond the aeration threshold demonstrates an important blind spot in interpreting depletion stress as overall crop stress. [Stage 1 season outcomes][heur]

## Unsupported or unresolved hypotheses

- A longer discount horizon reliably stabilizes learning. The seed-456 reversal contradicts that claim on the available panel. Higher entropy also failed to stabilize the seed-42 trajectories. [Seed drawdowns][learning] · [Controlled drawdowns][screen-learning]
- Enough training produces a unique, stable schedule. The recorded continuations were partially stable and reseeded at the restart. Longer uninterrupted training remains an open comparison. [Continuation stability][windows] · [Resumption ledger][follow]
- The policy anticipates rainfall, generalizes to new weather or soil, preserves marketable yield, or gives a practical advantage over threshold scheduling. Recent weather is observed. Direct rainfall perturbations were weak at the original control's tested references. Policy outcomes on validation and test seasons, field outcomes, and operating cost are absent from the archive. [Input sensitivity][sensitivity] · [Weather splits][weather] · [Run registry](06-experiment-registry.md)

## Experimental limits

The same three Yuma training windows recur across simulations. Day-to-day observations and checkpoints are dependent. Three training seeds capture some optimization variability at the equal budget for four configurations. The wider seven-variant screen is seed-42 evidence. One-factor changes support conditional comparisons of the coefficient interventions, with uncertainty about repeatability outside the tested seeds and weather. The selected stochastic diagnostics probe known regressions. They leave prevalence across training and the cause of the optimizer's regressions unresolved. [Suite ledger][follow] · [Stochastic selection][repro]

The model uses an approximate lettuce parameterization, fixed planting and maturity, ClayLoam at field capacity, and ideal application efficiency. The PPO records report dry biomass and a depletion proxy. Actual marketable yield, quality, agronomically calibrated water stress, and irrigator constraints require additional measurements or modeling. Irrigation productivity omits rainfall and stored water. Small biomass differences can change the two-metric Pareto ranking without showing a practically important effect. [Stage 1 assumptions](../../stage1/stage-1-environment.md) · [Episode metrics](../../../src/agents/metrics.py) · [Water/biomass comparison](02-experimental-analysis.md#development-benchmarks)

## Recommended next experiments

1. **Evaluate frozen development candidates on validation weather.** Compare the control and penalties 0.3 and 0.5 against the same fixed and moisture-threshold rules on 2024–2025. Set minimum meaningful water savings and acceptable biomass, stress, and drainage tolerances before seeing validation outcomes. Carry all three training seeds through that comparison. After locking the policy, baseline, and decision rule, evaluate once on the untouched 2025–2026 test season and report that season separately. Additional independent seasons would provide a stronger reliability estimate. [Weather splits][weather] · [Matched development differences][matched]
2. **Test mechanism and schedule stability.** Compare uninterrupted and resumed histories at the same 204,800-step budget with multiple seeds. Around regressions log raw-action distributions, bounded applied water, depletion severity, and fixed-input actions at denser checkpoints. Prospectively compare deterministic and stochastic deployment on the same weather. [Resumption ledger][follow] · [Stochastic diagnostics][stoch]
3. **Test environmental robustness and simulator relevance.** Vary soil and initial moisture prospectively under matched weather. Evaluate biomass and crop-quality or yield proxies against local measurements before making field claims. If a drainage penalty is studied, vary it alone and keep the current reward as the reference for cross-variant comparison. [Environmental assumptions](../../stage1/stage-1-environment.md) · [Common-reference reward](02-experimental-analysis.md#evidence-and-comparability)

[control]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/checkpoint_evaluation.csv
[heur]: ../../../results/verification/comparison_by_season.csv
[daily]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/evaluation_daily_derived.csv
[sensitivity]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/sensitivity_summary.csv
[stoch]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/stochastic_evaluation.csv
[screen-learning]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/learning_stability.csv
[matched]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/matched_configuration_differences.csv
[threshold]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/matched_threshold_outcomes.csv
[policy]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_policy_differences.csv
[learning]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/learning_stability.csv
[repro]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/reproducibility_summary.json
[windows]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/convergence_summary.csv
[follow]: ../../../results/suites/stage_3_followup_20261130T025956Z_yc0lxtx3/suite.json
[weather]: ../../../data/processed/quality_report.json
