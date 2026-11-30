# Experimental analysis

## Evidence and comparability

The archive contains 21 PPO training runs and 890 policy rollouts. The latter include 650 deterministic evaluations and 240 targeted stochastic evaluations. The three published deterministic panels contain 264, 252, and 396 rows respectively. They reuse archived seeds and checkpoints, so those panel totals overlap. The 24 Stage 1 executions independently include 12 deterministic policy–season pairs run twice. The read-only audit checked timesteps, episode and update counts, season labels, duplicate panel keys, maturity, daily-to-episode outcome totals, and native and common reward reconstruction. The archived integrity reports additionally check checkpoint update state, input compatibility, and replay. [Read-only audit](../../../scripts/research-analysis/archive.py) · [Control integrity report][control-audit] · [Screening integrity report][screen-audit] · [Repeatability][repeat]

Unless specified, checkpoint and benchmark metrics give each of the same three complete training seasons equal weight. Training averages summarize completed sampled episodes from an updating policy. Sample SD applies to the stated unit, such as episodes, seasons, or training seeds. Common-reference return is the sum of daily growth reward minus 0.005 times delivered irrigation in mm minus the depletion penalty. Penalty variants have different native rewards and retain those values in the archive. Gamma changes discounting in updates. All reported episode returns are undiscounted. Stress days count days with any positive end-of-day depletion proxy. Biomass is final above-ground dry matter. Irrigation productivity is the arithmetic mean of each season's biomass/applied irrigation ratio in t/ha/mm, undefined at zero irrigation. It omits rainfall, initial stored soil water, and other losses from the denominator. [Reward implementation][env] · [Episode definitions][metrics] · [Common scoring configuration][screen-manifest]

The README overview lists drainage among feedback signals. The implemented reward has growth, irrigation, and depletion terms. Drainage is recorded as an outcome and can affect growth through the simulator. The training split definition initially included 2020–2021. The weather record excludes it before training due to a missing December 2 measurement. Stage 1 reports include aeration diagnostics, while the PPO episode schema omits those diagnostics and a terminal yield field. A fixed crop maturity of 100 days and an episode cap of 120 days are separate settings. Completed archived evaluations reached maturity at 100 days. [Roadmap][root] · [Reward code][env] · [Weather quality][weather] · [PPO schema][metrics] · [Stage 1 diagnostics][heur]

## Learning rate, variance, and checkpoint regressions

The sampled control improved fastest early. Across 20,480-step blocks, mean return increased by +2.48, +0.60, +0.23, and +0.09 points compared with each previous block. The first-to-last 3.40-point gain breaks down as +2.17 from lower irrigation cost, +1.27 from growth, and −0.04 from the increased stress penalty. Season mix changed across blocks. The change in sampled SD after block 3 was small. PPO diagnostics showed value loss falling from 12.60 to 0.17, explained variance rising from 0.014 to 0.996, and action SD falling from 1.001 to 0.657 normalized units. Low value loss and small updates signal properties of the sampled optimization process. The all-season fixed-policy evaluation directly measures the regression that those metrics did not reveal. [Episode logs][episodes] · [Training period data][periods] · [PPO metrics][ppo-log]

| Training steps | Sampled return mean ± SD | Irrigation (mm) | Drainage (mm) | Biomass (t/ha) | Stress days |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–20,480 | 32.62 ± 2.25 | 682.5 | 435.1 | 3.613 | 2.1 |
| 20,481–40,960 | 35.10 ± 0.99 | 396.6 | 170.8 | 3.735 | 7.1 |
| 40,961–61,440 | 35.70 ± 0.84 | 326.6 | 103.7 | 3.747 | 4.5 |
| 61,441–81,920 | 35.93 ± 0.85 | 255.1 | 45.2 | 3.739 | 9.1 |
| 81,921–102,400 | 36.02 ± 0.86 | 248.0 | 27.8 | 3.739 | 7.2 |

![Sampled episode returns next to deterministic checkpoint returns](figures/01-learning-and-checkpoints.png)

*Figure 1. Raw episode returns and a trailing 50-episode mean appear on the left. The right shows 11 frozen deterministic checkpoints on identical weather, with each season and its mean plotted. The regression at 30,720 steps concentrated in the two drier seasons. The smooth sampled curve mixes policies and uneven season draws. Checkpoint spacing limits when the regression can be located.* [Episodes][episodes] · [Checkpoint data][control-eval] · [SVG](figures/01-learning-and-checkpoints.svg)

| Control checkpoint | Reference return | Irrigation (mm) | Biomass (t/ha) | Drainage (mm) | Stress days | Mean available water |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 26.970 | 997.9 | 3.19597 | 728.93 | 0.0 | 1.000 |
| 10,240 | 34.726 | 535.1 | 3.74014 | 277.74 | 0.0 | 0.999 |
| 20,480 | 36.016 | 273.8 | 3.74224 | 45.37 | 2.3 | 0.950 |
| 30,720 | 28.788 | 165.6 | 3.36790 | 0.00 | 77.7 | 0.577 |
| 51,200 | 35.333 | 201.2 | 3.74219 | 0.00 | 52.0 | 0.708 |
| 92,160 | 36.017 | 212.1 | 3.74222 | 1.25 | 36.3 | 0.751 |
| 102,400 | 36.230 | 218.6 | 3.74223 | 4.95 | 18.7 | 0.790 |

At 30,720, the 7.23-point drop from 20,480 combined a 3.74-point loss in growth reward with roughly 4.03 extra stress-penalty points and 0.54 points saved on water. Biomass losses were 0.706, 0.412, and 0.006 t/ha in seasons receiving 6.9, 7.7, and 64.8 mm of rain, respectively. The ratio of biomass to applied irrigation actually rose from 0.01368 to 0.02119 t/ha/mm during this regression as the denominator fell. That ratio alone would favor a poorer crop outcome. The prior mean-return peak was regained at 92,160 steps. For 8 of 30 adjacent same-season transitions, return improved while drainage rose. Endpoint return exceeded the 20,480 value by only 0.214 despite 55.2 mm less water, 40.4 mm less drainage, and 16.3 extra stress days. [Checkpoint data][control-eval] · [Same-season transitions][transitions]

## Development benchmarks

| Policy | Reference return | Irrigation (mm) | Biomass (t/ha) | Drainage (mm) | Stress days | Biomass / irrigation (t/ha/mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO control at 102,400 | 36.230 | 218.60 | 3.7422 | 4.95 | 18.7 | 0.01797 |
| Moisture threshold | 35.990 | 216.67 | 3.7401 | 5.29 | 22.0 | 0.01779 |
| Fixed schedule | 34.703 | 340.00 | 3.7104 | 98.12 | 18.0 | 0.01091 |
| No irrigation | 8.861 | 0.00 | 1.8771 | 0.00 | 95.7 | Undefined |
| Excessive irrigation | −6.395 | 2,000.00 | 0.3605 | 1,742.35 | 0.0 | 0.00018 |

PPO used 35.7% less water than the fixed schedule, grew slightly more biomass in all three seasons, and lowered mean drainage by about 93 mm. The fixed rule remained slightly better on average depletion days. No irrigation used the least water with roughly half PPO's biomass. Excessive irrigation recorded zero depletion days and the lowest biomass, with a mean of 97 days past an end-of-day aeration threshold. Conditions at both ends of the water range matter. [Stage 1 seasonal records][heur] · [PPO checkpoint outcomes][control-eval]

| Season | Rain (mm) | PPO minus threshold irrigation (mm) | Biomass change (t/ha) | Stress change (days) | Drainage change (mm) | Return change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021–2022 | 6.9 | +14.77 | +0.00643 | −9 | +6.26 | +0.306 |
| 2022–2023 | 7.7 | +0.59 | −0.00001 | +9 | −1.05 | +0.124 |
| 2023–2024 | 64.8 | −9.57 | +0.00012 | −10 | −6.23 | +0.291 |

The control exceeded threshold return in all three paired seasons. It saved irrigation in only the wettest season and used 1.93 mm more on average. Its mean irrigation productivity was about 1% above threshold, with season ratios below threshold in the first two seasons and above it in the third. Compared with threshold, the control's 0.24-point mean return gain, 0.0022 t/ha biomass gain, and inconsistent water savings make a weak practical case for PPO's extra training and evaluation complexity on the recorded panel. The higher-penalty policies expose a larger water-saving alternative with a stress cost. [Stage 1 seasonal records][heur] · [Season-matched comparisons][matched]

![Water and dry biomass across benchmarks and PPO policies](figures/02-water-and-biomass.png)

*Figure 2. Left, three-season means for four heuristics and eight endpoint PPO policies with an exact nondominated frontier. The dotted line connects observed nondominated policies and does not estimate feasible intermediate policies. Right, the local comparison shows each season's threshold and PPO endpoints. Most biomass separation in the right panel is between seasons. The two-objective frontier leaves out stress, drainage, and uncertainty. Near-identical biomass values can alter exact dominance.* [Heuristic outcomes][heur] · [Screen evaluation][screen-eval] · [SVG](figures/02-water-and-biomass.svg)

## Seven one-factor experiments

Shared conditions were seed 42, CPU, architecture, start tensors, water action bounds, soil and weather, 102,400 environment steps, evaluation dates, and all remaining effective settings for each comparison. Each intervention isolates its named coefficient within this particular software setup and seed. The gamma and entropy variants used the reference irrigation penalty of 0.1. Delta columns compare deterministic three-season endpoint means with the PPO control. Maximum drawdown measures a checkpoint peak-to-later-trough decline in the three-season mean common return. [Suite ledger][screen-suite] · [Audit][screen-audit] · [Outcomes][screen-summary] · [Drawdowns][screen-stability]

| Variant | Setting | Native return | Reference return | Δ irrigation (mm) | Biomass (t/ha) | Δ stress days | Δ drainage (mm) | Max drawdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | Water 0.1, γ 0.99, entropy 0 | 36.230 | 36.230 | 0.00 | 3.74223 | 0.0 | 0.00 | 7.23 |
| E1A | Water 0.2 | 34.981 | 36.056 | −3.72 | 3.74221 | +11.3 | −0.39 | 9.58 |
| E1B | Water 0.3 | 33.720 | 35.827 | −7.91 | 3.74212 | +24.7 | −3.51 | 3.72 |
| E1C | Water 0.5 | 31.313 | 35.444 | −12.01 | 3.74186 | +39.3 | −2.69 | 5.09 |
| E2A | γ 0.95 | 35.805 | 35.805 | +2.80 | 3.74198 | +16.0 | +3.96 | 1.35 |
| E2B | γ 0.999 | 36.093 | 36.093 | −3.28 | 3.74221 | +8.7 | −2.44 | 1.19 |
| E3A | Entropy 0.001 | 36.152 | 36.152 | −3.38 | 3.74222 | +8.7 | −1.17 | 7.57 |
| E3B | Entropy 0.01 | 36.133 | 36.133 | −1.30 | 3.74222 | +7.0 | +1.20 | 9.51 |

- **Water penalty.** The monotonic mean water savings at seed 42 suggest that the agent responds to the higher marginal cost. All three variants increased depletion days and fell below the control on reference return. Drainage was lowest at 0.3 rather than at 0.5. E1A regressed more than the control. E1C saved water against the threshold in all three seasons. [Outcomes][screen-summary] · [Paired contrasts][matched]
- **Discount factor.** At 30,720, γ 0.95 and γ 0.999 scored 34.88 and 35.96 compared with control 28.79. Both used more stress days at the endpoint. The shorter-horizon variant also used more water and drained more. The longer-horizon variant exposed a narrower drawdown at this seed that could be tested across fresh runs. Its peak 36.31 occurred at 51,200 steps. [Checkpoint data][screen-eval] · [Drawdowns][screen-stability]
- **Entropy.** At entropy 0.01, final Gaussian SD rose to 0.799 from 0.657, and late training raw action clipping rose from 59.9% to 63.6%. The fixed-policy drawdown deepened to 9.51. At 0.001, SD was 0.665, late clipping 60.2%, and drawdown 7.57. These runs show wider raw sampling and continued deterministic regressions. [Behavior comparison][screen-behavior] · [Drawdowns][screen-stability]

![All seven treatment effects relative to control](figures/03-controlled-effects.png)

*Figure 3. Endpoint differences in irrigation, stress days, and common-reference return for all seven changes. The water-penalty series increasingly favors irrigation savings at the cost of depletion days. Single-seed effects are conditional on this experimental run and the repeated development weather.* [Checkpoint panel][screen-eval] · [SVG](figures/03-controlled-effects.svg)

## Continued training and stability

| Seed-42 configuration | Reference return, start → end | Δ irrigation (mm) | Δ biomass (t/ha, rounded) | Δ stress days | Δ drainage (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| Control | 36.230 → 35.889 | −1.40 | −0.00007 | +18.0 | +2.43 |
| γ 0.999 | 36.093 → 36.017 | +3.91 | −0.00002 | −0.3 | +2.52 |
| Water 0.3 | 35.827 → 35.830 | −1.63 | +0.00003 | −1.0 | −0.40 |
| Water 0.5 | 35.444 → 35.652 | +0.66 | +0.00026 | −7.0 | −1.42 |

All four resumed runs lost 0.46–0.60 common-return points at their first new checkpoint. The optimizer state was restored, while episodes, rollout buffers, and random streams restarted. This comparison estimates what happened on four resumed paths. It leaves the influence of restart unisolated. The control and γ 0.999 never exceeded their pre-restart mean return during continuation. Weight 0.5 made the largest endpoint improvement and reached a higher intermediate peak of 35.793 at 163,840. [Endpoint outcomes][extension] · [Checkpoint differences][extension-diff] · [Restart ledger][follow-suite]

![Irrigation, return, and stress during continuation training](figures/06-resumed-training.png)

*Figure 6. Means over the same three weather seasons from 102,400 to 204,800 cumulative steps. A small gain at the highest water penalty and limited change in averages coexist with changing day-to-day policy behavior. The first point precedes resumption. The plot covers one training seed and a resumed optimization path.* [Continuation checkpoints][extended-eval] · [SVG](figures/06-resumed-training.svg)

The follow-up called a four-checkpoint window stable when relative mean-return and biomass ranges were within 1%, irrigation within 5%, and each of three adjacent mean absolute changes in fixed-input prediction or daily trajectory was below 0.5 mm for the respective behavior criterion. Counts below are consecutive passing windows ending at 204,800. Aggregate return stability at the control and γ 0.999 coexisted with a failure of their return criterion on 2022–2023. All four exceeded the final fixed-input threshold on 2021–2022. Weight 0.3 sustained fixed-input stability on the pooled panel while its final mean-return window failed. The conditions support partial stabilization only. [Window definitions](../../stage3/ppo-followup.md) · [Stability data][windows] · [Fixed-input changes][fixed-changes]

| Configuration | Return | Irrigation | Biomass | Fixed-input predictions | Daily trajectory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 4 | 4 | 13 | 0 | 0 |
| γ 0.999 | 4 | 4 | 17 | 1 | 1 |
| Water 0.3 | 0 | 10 | 14 | 10 | 1 |
| Water 0.5 | 0 | 10 | 14 | 0 | 1 |

## Seed repeatability, weather dependence, and generalization

| Configuration at 102,400 | Reference return mean ± seed SD | Irrigation (mm) | Biomass (t/ha) | Stress days | Drainage (mm) | Biomass / irrigation (t/ha/mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 36.123 ± 0.102 | 217.37 | 3.74222 | 24.9 | 6.21 | 0.01812 |
| γ 0.999 | 34.573 ± 2.715 | 212.33 | 3.69300 | 40.2 | 2.39 | 0.01812 |
| Water 0.3 | 35.512 ± 0.589 | 207.16 | 3.74155 | 48.1 | 3.04 | 0.01903 |
| Water 0.5 | 35.198 ± 0.385 | 203.93 | 3.74063 | 61.9 | 2.97 | 0.01931 |

The γ 0.999/control maximum drawdowns were 1.19/7.23, 0.55/0.88, and 13.93/0.54 for seeds 42, 123, and 456. At seed 456, γ 0.999 finished 4.67 points and 0.148 t/ha below matched control with 47.7 extra stress days. The two higher water penalties saved 7.91–11.69 and 11.06–17.27 mm across matched seed means, respectively. The 0.3 reduction occurred in eight of nine season pairs, and the 0.5 reduction in all nine. Both kept at least 99.87% of matched control biomass in every pair, raised average stress, and lost common-reference return in every pair. Weight 0.5 saved 2.90–30.38 mm relative to threshold in every matched pair, with a much greater depletion burden overall. Across the screen, only seed 42 covers water 0.2, gamma 0.95, and either entropy intervention. [Seed means][seed-level] · [Paired differences][seed-matched] · [Threshold matches][seed-threshold] · [Seed drawdowns][seed-learning]

![Seed-specific learning and water penalty effects](figures/05-seed-reliability.png)

*Figure 5. Top, deterministic returns by checkpoint for the control and γ 0.999. Bottom, water change and stress change from the matched control at the final checkpoint for penalties 0.3 and 0.5. The lines in the bottom panels connect each comparison to its control at zero. Each point is based on the same three weather seasons. The three training seeds give descriptive repeatability on this panel.* [Checkpoint evaluations][seed-eval] · [SVG](figures/05-seed-reliability.svg)

All 890 archived PPO policy rollouts were on the training split. Variation across the three historical seasons establishes conditional weather sensitivity. It cannot estimate performance on unseen weather or diagnose the size of a generalization gap. The validation season is 2024–2025. The held-out test season is 2025–2026. Their completeness checks do not supply policy, crop, or reliability outcomes. There is also no archive of altered soil, starting moisture, planting date, irrigation constraints, or forecast-based policies. Repeated weather, temporally dependent observations, sparse checkpoints, and three training seeds call for descriptive contrasts. [Weather split record][weather] · [Rollout audit](../../../scripts/research-analysis/archive.py) · [Experiment registry](06-experiment-registry.md)

[root]: ../../../README.md
[env]: ../../../src/environment/irrigation_env.py
[metrics]: ../../../src/agents/metrics.py
[weather]: ../../../data/processed/quality_report.json
[heur]: ../../../results/verification/comparison_by_season.csv
[repeat]: ../../../results/verification/repeatability.csv
[control-audit]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/data_integrity.json
[episodes]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/logs/episode_metrics.csv
[ppo-log]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/logs/ppo_metrics.csv
[periods]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/training_period_statistics.csv
[control-eval]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/checkpoint_evaluation.csv
[transitions]: ../../../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/checkpoint_transitions.csv
[screen-suite]: ../../../results/suites/stage_3_4_20261130T023829Z_kqzb9huc/suite.json
[screen-manifest]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/manifest.json
[screen-audit]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/data_integrity.json
[screen-summary]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/experiment_summary.csv
[screen-stability]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/learning_stability.csv
[screen-eval]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/checkpoint_evaluation.csv
[screen-behavior]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/behavior_comparisons.csv
[matched]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/season_matched_comparisons.csv
[follow-suite]: ../../../results/suites/stage_3_followup_20261130T025956Z_yc0lxtx3/suite.json
[extension]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/extended_training_comparison.csv
[extension-diff]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/extended_training_differences.csv
[extended-eval]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/checkpoint_evaluation.csv
[windows]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/convergence_summary.csv
[fixed-changes]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/policy_change_metrics.csv
[seed-eval]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/checkpoint_evaluation.csv
[seed-level]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/seed_level_results.csv
[seed-matched]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/matched_configuration_differences.csv
[seed-threshold]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/matched_threshold_outcomes.csv
[seed-learning]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/learning_stability.csv
