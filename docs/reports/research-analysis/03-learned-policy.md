# What the PPO policy learned

## From daily watering to selective application

A normalized action of zero requests 10 mm. The initialized policy therefore delivered almost exactly 10 mm per day in all three seasons. The early trained control reduced that to smaller daily applications. The sharp reduction at 30,720 also pushed parts of the trajectory into soil conditions the final policy seldom visited. By 102,400, 125 of 300 days received exactly zero irrigation. The 175 nonzero events had a median of 2.89 mm, a middle half of 1.28–5.48 mm, and a maximum of 16.37 mm. There were 70, 67, and 38 positive days in the three seasons in chronological order. Counting only applications of at least 1 mm gives 59, 50, and 34 days. The evidence shows many small applications with occasional larger doses and substantial skipped days. [Daily checkpoint records][daily] · [Action definitions][behavior]

| Control checkpoint | Days with applied water / 300 | Median on positive days (mm) | Mean irrigation (mm/season) | Lowest pre-action water fraction |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 300 | 9.98 | 997.9 | 1.000 |
| 20,480 | 300 | 2.35 | 273.8 | 0.594 |
| 30,720 | 251 | 1.59 | 165.6 | 0.172 |
| 102,400 | 175 | 2.89 | 218.6 | 0.653 |

At the final checkpoint, 47.7% of actions were at or below −0.95, while exactly zero delivered water occurred on 41.7% of days. No action reached the upper saturation threshold of +0.95. In the sampled training logs, the fraction of raw actions that required clipping increased from 37.0% to 59.9% between the first and last fifths, even as the learned Gaussian SD fell. Evaluation logs provide bounded actions. A near-limit deterministic action or a zero application cannot establish whether the unbounded action fell past a limit. [Action statistics][actionstats] · [Training progression][periods] · [Metric schema][metrics]

## Timing depends on crop age and weather

The stage bands are elapsed-day thirds of the 100-day maturity horizon, computed before each action. They correspond to growing days 1–34, 35–67, and 68–100 in the archived runs. Calendar landmarks in the crop configuration are establishment at 20 days, maximum rooting at 60, senescence at 90, and maturity at 100. The stage bands pool across those landmarks. Recorded variation therefore describes early, middle, and late portions of the episode. It cannot isolate a physiological stage effect. [Stage implementation][behavior] · [Crop configuration][crop]

| Season | Early / middle / late (mm/day) | Following rain (n, mm/day) | Other days (n, mm/day) |
| --- | ---: | ---: | ---: |
| 2021–2022 | 3.62 / 1.17 / 3.43 | 3, 0.82 | 97, 2.81 |
| 2022–2023 | 3.18 / 1.20 / 2.21 | 8, 0.78 | 92, 2.33 |
| 2023–2024 | 3.18 / 1.14 / 0.45 | 13, 0.27 | 87, 1.80 |

The final control watered more early in every season. Irrigation rose again in the late band in the two drier seasons, and fell further in the wettest season. Across the 300 days, mean application decreased from 2.72 mm at pre-action water fraction ≤0.7 to 2.67, 1.69, and 0.95 mm in the successive 0.1-wide bands up to 1.0. Stages, weather, and past irrigation all influence which soil states are encountered. [Daily checkpoint records][daily] · [Temporal behavior][temporal]

![Daily irrigation, mirrored rainfall, soil water, and biomass across the three seasons](figures/04-seasonal-decisions.png)

*Figure 4. Final deterministic PPO control on each development season. Rain is plotted downward. The middle row shows the available-water fraction before acting, and the dashed line marks the threshold heuristic's trigger fraction as a visual reference. The bottom row shows end-of-day dry biomass. Dotted lines mark elapsed-day thirds. The wettest season has the fewest irrigation events and minimal late application. These three trajectories reflect both policy responses and the outcomes of earlier actions.* [Daily trajectory source][daily] · [Threshold rule](../../../scripts/validate_environment.py) · [SVG](figures/04-seasonal-decisions.svg)

## Input response and the limits of attribution

Across final control trajectories, Pearson correlations with irrigation were +0.805 for previous-day reference ET, +0.359 for mean temperature, −0.278 for canopy cover, −0.227 for pre-action water, −0.198 for elapsed time, and −0.095 for previous-day rain. Days after rain had less irrigation in all three seasons. Day-to-day changes in recent rain and soil water occur together, especially late in the wet season, and the policy has no forecast input. This supports an association with recent rain and wetness. It cannot establish anticipatory irrigation decisions or a strong direct rainfall effect. [Logged observation associations][corr] · [Environment observations][env]

Controlled input sweeps strengthen the evidence that the network responds to soil water. Holding the other five features fixed, irrigation was nonincreasing with available water at each of nine references. Across those references, changing soil water produced ranges of 5.22–20.00 mm. Ranges were 0–8.60 mm for reference ET, 0–3.83 for temperature, 0–2.44 for time, 0–1.23 for canopy, and 0–0.94 for rain over the tested grids. The policy's weak on-trajectory soil correlation can coexist with strong response to dry inputs because its final trajectories stayed at or above 0.653 before action. Some sweep combinations lie outside observed trajectories. A one-input sweep tests the frozen network, while a counterfactual season would also change the subsequent simulator state. [Sensitivity summaries][sensitivity] · [Exact sweep inputs and outputs][sensitivity-grid] · [Daily checkpoint records][daily]

## Sampling can compensate during a regression

At each of four selected control checkpoints, five evaluation seeds sampled actions in each development season. The table compares the common-return means and shows all sampled physical outcomes. At 30,720, all 15 samples beat the deterministic counterpart for their own season, using 146.8 mm more water and adding 100.3 mm of drainage on average. At 20,480 and 102,400 the sampled return was lower in every season on average. The advantage of sampling depended on the frozen policy and point in training. [Sampled evaluations][stoch] · [Deterministic outcomes][screen-eval]

| Checkpoint | Deterministic return | Sampled return | Sampled irrigation (mm) | Sampled biomass (t/ha) | Sampled stress days | Sampled drainage (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,480 | 36.02 | 34.74 | 486.0 | 3.731 | 4.2 | 249.2 |
| 30,720 | 28.79 | 35.44 | 312.4 | 3.736 | 11.0 | 100.3 |
| 40,960 | 33.86 | 35.40 | 353.6 | 3.738 | 7.5 | 133.7 |
| 102,400 | 36.23 | 36.11 | 249.3 | 3.742 | 4.5 | 30.5 |

The four follow-up diagnostics selected runs with substantial deterministic losses. In every triggering season, the five sampled rollouts outscored the focal deterministic checkpoint. At γ 0.999, seed 456, step 61,440 on 2021–2022, sampling increased return from 15.41 to 35.51 and biomass from 2.57 to 3.79 t/ha. Irrigation rose from 167.2 to 312.1 mm, drainage from 0 to 74.0 mm, and stress fell from 98 to 20.4 days. This is evidence of sampling compensation in those selected regressions. It gives no frequency estimate over all checkpoints and leaves the optimizer mechanism unresolved. [Diagnostic selection and seeds][repro-summary] · [Follow-up sampled comparisons][seed-stoch]

## Similar outcomes can come from different schedules

Control seed endpoints varied by only 0.204 common-return points. The same checkpointed policies disagreed by 0.71–1.47 mm on average across seed pairs using the same 74 reference observations, with a maximum difference of 9.94 mm. Date-matched trajectories differed by 0.44–1.46 mm on average. The highest penalty reduced average cross-seed fixed-input differences to 0.47–0.81 mm, yet date-matched differences reached 18.41 mm on individual days. Even at the end of continuation, the control's last adjustment changed daily irrigation by 0.54 mm on average and by up to 12.65 mm on a single day. [Fixed-input seed contrasts][policy-seed] · [Date-matched seed contrasts][trajectory-seed] · [Continuation changes][extended-trajectory]

There is a recognizable family of strategies. Water early, skip many days, increase application in some drier states, and change schedule across weather. The records support useful simulated control behavior and a response to the reward's water cost. They also show weak alignment between separate objectives. A policy can obtain near-constant terminal biomass with many more depletion days, and it can improve return while increasing drainage because drainage has no direct penalty. Every archived policy evaluation matured, providing no evidence of early termination to avoid penalties. The ability to learn a single robust schedule, consistently react to rainfall in isolation, or preserve marketable yield remains unresolved. [Continuation analysis](02-experimental-analysis.md#continued-training-and-stability) · [Reward implementation][env] · [Checkpoint audits][screen-audit]

[daily]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/evaluation_daily_derived.csv
[actionstats]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/action_statistics.csv
[periods]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/training_period_statistics.csv
[temporal]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/temporal_behavior.csv
[corr]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/observation_action_correlations.csv
[sensitivity]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/sensitivity_summary.csv
[sensitivity-grid]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/policy_sensitivity.csv
[metrics]: ../../../src/agents/metrics.py
[behavior]: ../../../src/analysis/behavior.py
[env]: ../../../src/environment/irrigation_env.py
[crop]: ../../../configs/crop.yaml
[stoch]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/stochastic_evaluation.csv
[screen-eval]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/checkpoint_evaluation.csv
[screen-audit]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/data_integrity.json
[repro-summary]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/reproducibility_summary.json
[seed-stoch]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/stochastic_comparison.csv
[policy-seed]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_policy_differences.csv
[trajectory-seed]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_trajectory_differences.csv
[extended-trajectory]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/trajectory_change_metrics.csv
