# PPO irrigation baseline · November 29, 2026

## Experiment status

The fresh seed-42 CPU run completed 102,400 environment steps, 100 PPO
cycles, and 1,024 complete 100-day training episodes in 110.3 seconds.
Recorded episodes used 2021–2022, 2022–2023, and 2023–2024 respectively
342, 336, and 346 times. All 11 unique policies passed the checkpoint audit,
and each completed one deterministic rollout per season. All 33 evaluated
episodes reached maturity. The run used one training seed and the three
development seasons. [Run manifest][manifest] · [Integrity audit][integrity]

## Learning progression

Mean sampled training return increased from 32.62 in the first fifth of
training to 36.02 in the last. Mean irrigation dropped from 682.5 to 248.0 mm
and drainage from 435.1 to 27.8 mm. Mean biomass rose from 3.613 to 3.739 t/ha,
with most of the gain in the first two periods. Stress increased from 2.1 to
7.2 days per episode as irrigation fell. Irrigation cost explained 2.17 of the
3.40-point return gain, and growth reward contributed another 1.27 points.
Stress penalty rose slightly. Season frequencies varied by period.
[Training statistics][periods] · [Return progression][learning]

The fixed-policy comparison reveals a regression hidden by the upward
training-period means. At 20,480 steps the deterministic return averaged 36.02
across seasons. At 30,720 it fell to 28.79 with irrigation dropping from 273.8
to 165.6 mm, stress days rising from 2.3 to 77.7, and biomass falling from
3.742 to 3.368 t/ha. The loss was largest in the two drier seasons. Return
recovered to 36.23 at the end, while biomass was already near its final level
at 20,480. From 20,480 to 102,400 steps, the policy used another 55.2 mm less
irrigation and drained 40.4 mm less, with 16.3 more stress days. In eight of
30 adjacent same-season checkpoint comparisons, return improved while drainage
rose. Two increases coincided with biomass declines of at most 0.000012 t/ha.
The recorded episodes showed no early termination that could avoid future
penalties. [Checkpoint data][evaluation] · [Matched changes][transitions]

PPO's action-distribution SD fell from 1.001 to 0.657 in normalized units.
Value loss fell from 12.60 to 0.17 and explained variance rose from 0.014 to
0.996, consistent with improved fit to the sampled rollout returns.
Approximate KL peaked at 0.0102 and clip fraction at 0.112. These update
metrics did not resolve the deterministic return dip. The regression
coincided with under-irrigation and higher stress in the simulated
trajectories. [Optimization data][ppo] · [Checkpoint return][returns]

## Development comparisons

The table gives unweighted means over the three matched seasons. The
deterministic PPO return had a cross-season sample SD of 2.17 at initialization
and 1.12 at the end.

| Policy | Return | Irrigation (mm) | Biomass (t/ha) | Drainage (mm) | Stress days |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO at 0 steps | 26.97 | 997.9 | 3.196 | 728.9 | 0.0 |
| PPO at 102,400 steps | 36.23 | 218.6 | 3.742 | 4.9 | 18.7 |
| Moisture threshold | 35.99 | 216.7 | 3.740 | 5.3 | 22.0 |
| Fixed schedule | 34.70 | 340.0 | 3.710 | 98.1 | 18.0 |
| No irrigation | 8.86 | 0.0 | 1.877 | 0.0 | 95.7 |
| Excessive irrigation | −6.39 | 2,000.0 | 0.361 | 1,742.4 | 0.0 |

The final policy improved return over the untrained policy in every season.
It used 78.1% less irrigation on average and increased biomass by 0.546 t/ha.
It exceeded the threshold policy's return in each season, with a mean gain of
0.24 points and 1.9 mm higher mean irrigation. It used 35.7% less irrigation
than the fixed schedule. Improvements over the threshold policy are small
relative to the spread across seasons. The matched data describe the
development panel only. [Diagnostic comparisons][diagnostics]

## Learned decisions

The untrained policy applied nearly 10 mm every day. By the end, 47.7% of
deterministic decisions were near the lower action bound and 41.7% applied
exactly zero irrigation. The policy never reached upper saturation in
deterministic evaluation. Irrigation was lower on days following rain in all
three final rollouts and lowest in the middle third in the two drier seasons.
In the wettest season, mean irrigation continued to fall through the final
third. The final policy encountered no before-action soil water below 0.5 under
the tested weather. In training, raw action clipping rose from 37.0% of days
in the first period to 59.9% in the last, even as the sampling distribution
narrowed. [Action statistics][actions] · [Temporal behavior][temporal]

At the final checkpoint, previous-day reference ET had the strongest pooled
trajectory correlation with applied irrigation among the six inputs
(Pearson 0.81, Spearman 0.76). Soil water had a weaker negative correlation
(−0.23 and −0.31). Controlled perturbations reduced predicted irrigation as
soil water increased at every final-policy reference. Varying soil water over
its full bounds produced a 5.2–20.0 mm response range depending on the
reference. Reference ET responses ranged from 0 to 8.6 mm. The contrast is
consistent with the policy responding strongly to dry states that its final
rollouts rarely encountered. Clipping and the choice of reference states
affect response ranges. [Correlations][correlation] · [Sensitivity][sensitivity]

## Limitations and hypotheses

The weather panel has three seasons and repeated, temporally dependent
trajectories. A single training seed cannot estimate run-to-run variability.
The simulator's stress variable measures depletion. Irrigation sensitivity
describes the network when one input changes, including state combinations
that can fall outside the observed trajectory distribution.

- **Sampling and deterministic behavior.** Stochastic actions may compensate
  for insufficient irrigation under the fixed mean policy near 30,720 steps.
  A later controlled comparison of action distributions and resulting state
  occupancy could test this explanation.
- **Exposure to seasonal water deficits.** A drop in irrigation produced much
  greater biomass loss in the two low-rainfall seasons at 30,720. Compare
  matched runs across seeds to test whether deterministic under-irrigation
  in these seasons recurs at similar policy states.
- **Reward trade-offs.** Several return gains accompanied higher drainage,
  including late recovery from high depletion stress. This suggests that
  the growth and depletion terms can favor water input even when it adds
  drainage. A future reward study could isolate that trade-off against the
  unchanged control.

[manifest]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/manifest.json
[integrity]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/data_integrity.json
[periods]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/training_period_statistics.csv
[learning]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/plots/learning/episode_return.png
[evaluation]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/checkpoint_evaluation.csv
[transitions]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/checkpoint_transitions.csv
[ppo]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/logs/ppo_metrics.csv
[returns]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/plots/evaluation/aggregate_return.png
[diagnostics]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/baseline_comparison.csv
[actions]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/action_statistics.csv
[temporal]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/temporal_behavior.csv
[correlation]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/observation_action_correlations.csv
[sensitivity]: ../results/experiments/ppo_baseline_v1_20261130T015047Z_h0gjflqa/analysis/sensitivity_summary.csv
