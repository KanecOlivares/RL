# PPO controlled experiments · November 29, 2026

## Protocol and execution

Seven new seed-42 PPO runs varied one coefficient at a time. The archived
seed-42 PPO run served as the control. The three complete training seasons,
initial conditions, simulator, architecture, and remaining PPO settings were
held fixed. The analysis measured return, biomass, irrigation, stress, drainage,
action behavior, and checkpoint stability. Irrigation-penalty runs retained
their native rewards, and every policy was scored under the original reward
using its logged physical outcomes. All returns below are undiscounted.
[Protocol][protocol] · [Suite ledger][suite]

The seven runs completed 716,800 total steps, 700 PPO cycles, and 7,168
100-day training episodes, with no partial episodes. Training took 111.3–130.1
seconds per variant, totaling 875.3 seconds summed across runs. Training and
evaluation together took 379.8 seconds elapsed with up to three concurrent
workers. The suite saved 77 unique within-run policy checkpoints and completed
231 new deterministic rollouts. The comparison reused 33 deterministic control
rollouts and added 60 seeded stochastic control rollouts. All training and
evaluation used the original three training seasons. The audits verified
identical initialized tensors, fully updated checkpoints, reward reconstruction,
and replayed actions. All 1,125 checked raw files were unchanged by analysis.
[Run summary][summary] · [Data integrity][integrity]

## Final deterministic policies

Each row is an unweighted mean over the same three seasons. Reference-return
sample SD across seasons ranged from 1.12 to 1.51 across the eight PPO runs.

| ID | Changed setting | Native return | Reference return | Irrigation (mm) | Biomass (t/ha) | Stress days | Drainage (mm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | Original | 36.230 | 36.230 | 218.6 | 3.7422 | 18.7 | 4.9 |
| E1A | Irrigation 0.2 | 34.981 | 36.056 | 214.9 | 3.7422 | 30.0 | 4.6 |
| E1B | Irrigation 0.3 | 33.720 | 35.827 | 210.7 | 3.7421 | 43.3 | 1.4 |
| E1C | Irrigation 0.5 | 31.313 | 35.444 | 206.6 | 3.7419 | 58.0 | 2.3 |
| E2A | Gamma 0.95 | 35.805 | 35.805 | 221.4 | 3.7420 | 34.7 | 8.9 |
| E2B | Gamma 0.999 | 36.093 | 36.093 | 215.3 | 3.7422 | 27.3 | 2.5 |
| E3A | Entropy 0.001 | 36.152 | 36.152 | 215.2 | 3.7422 | 27.3 | 3.8 |
| E3B | Entropy 0.01 | 36.133 | 36.133 | 217.3 | 3.7422 | 25.7 | 6.2 |
| Moisture threshold | Stage 1 | 35.990 | 35.990 | 216.7 | 3.7401 | 22.0 | 5.3 |
| Fixed schedule | Stage 1 | 34.703 | 34.703 | 340.0 | 3.7104 | 18.0 | 98.1 |

All seven variants ended below the control on the common objective. Every PPO
configuration retained at least 99% of the threshold heuristic’s biomass in
each season. This is an exploratory screen. E1C alone used less water than the
threshold in every matched season, by 2.9, 6.9, and 20.4 mm respectively.
Its biomass differences were +0.00614, −0.00051, and −0.00021 t/ha. Its mean
stress rose to 58.0 days, versus 22.0 for the threshold. All variants used
less water than the fixed schedule while slightly increasing mean biomass.
The exact pooled irrigation–biomass Pareto calculation marks E2B as dominated
by E3A, whose water use is 0.11 mm lower and biomass 0.000011 t/ha higher.
Two-metric dominance leaves out E2B’s lower drainage and smaller checkpoint
drawdown. [Matched outcomes][matched] · [Continuous trade-offs][tradeoffs]

## Irrigation penalty

Higher penalties progressively reduced final irrigation by 3.7, 7.9, and
12.0 mm relative to the PPO control. Irrigation efficiency rose from 0.0180
to 0.0190 t/ha/mm at the highest weight. Biomass stayed similar, while stress
days increased and common-reference return fell at each weight. E1B yielded the
lowest mean final drainage, 1.4 mm. For E1C, mean native training return rose
from 23.46 to 31.56 between the first and last training fifths, and common
return rose from 33.47 to 35.91. Those sampled training gains coexist with a
lower fixed-policy reference return than the control. E1A had a 9.58-point
maximum reference drawdown. E1B and E1C had smaller drawdowns of 3.72 and
5.09 points, respectively. The evidence favors retaining this family as a
water-versus-stress trade-off. [Learning periods][periods] · [Reward figures][reward_plot]

## Discount horizon

Both gamma variants reduced the control’s 7.23-point maximum checkpoint
drawdown. Gamma 0.95 reached 36.23 at 20,480 steps and fell by 1.35 at the
next checkpoint. Gamma 0.999 reached 36.31 at 51,200 steps and had a maximum
drawdown of 1.19. At 30,720 steps the two variants averaged 34.88 and 35.96
return, compared with 28.79 for the control. The gamma 0.999 policy applied
more irrigation in all three growing-stage averages at that checkpoint and
later ended with 3.3 mm less irrigation and 2.4 mm less drainage than the
control. Both gamma variants had more final stress days. Final explained
variance was 0.986 for gamma 0.95 and 0.998 for gamma 0.999. Their final
value losses were 0.124 and 0.191, computed on different discounted targets.
The matched outcome data support investigating the apparent stability gain
across training seeds. [Stability data][stability] · [Gamma trajectories][gamma_plot]

## Entropy and behavior

An entropy coefficient of 0.01 raised final Gaussian action SD from 0.657
to 0.799 and policy entropy from 1.005 to 1.201. Final-period raw clipping
increased from 59.9% to 63.6%. Its deterministic lower saturation was
51.7% versus 47.7% for the control. Neither final policy reached upper
saturation. The larger entropy variant fell 9.51 points at 30,720 steps, a
larger drop than the control’s 7.23. The 0.001 variant tracked the control more
closely, with SD 0.665, clipping 60.2%, and a 7.57-point drawdown. By the
measures recorded here, broadening exploration did not stabilize deterministic
performance. [Behavior summaries][behavior] · [Entropy figures][entropy_plot]

Final daily irrigation was positively associated with previous-day
reference ET across all eight policies. Pooled Pearson correlations ranged
from 0.69 to 0.82. Associations with before-action soil water were negative,
from −0.34 to −0.20. The shared sensitivity grids showed a full 0–20 mm
soil-water response at some reference states for every final policy.
The logged action and observation distributions reflect both the policy and
the states it encountered. The sensitivity grids can include combinations
outside observed trajectories. [Observation data][correlations] · [Sensitivity data][sensitivity]

## Stochastic diagnostic of the control regression

At 30,720 steps **all 15 stochastic rollouts** exceeded the deterministic
return for their season. The pooled stochastic mean was 35.44 versus 28.79.
Irrigation was 312.4 versus 165.6 mm, biomass was 3.736 versus 3.368 t/ha,
and water stress was 11.0 versus 77.7 days. Stochastic drainage was 100.3 mm
versus 0.0, so extra water also carried a clear cost. The other tested
checkpoints had smaller or mixed differences. At 20,480 and 102,400 steps,
the stochastic mean was lower than the deterministic return in each season.
These observations support the compensation hypothesis at 30,720 for this
frozen policy. The test cannot isolate why PPO entered that policy state.
Evaluation exposes bounded actions, so raw stochastic clipping is undefined.
[Seeded results][stochastic] · [Diagnostic figure][stochastic_plot]

## Limits and follow-up hypotheses

There is one training seed and three development seasons. Adjacent checkpoints,
daily decisions, and repeated weather trajectories are dependent. Reported
variation across weather seasons or evaluation seeds cannot estimate training
seed variability. The simulator’s depletion index and the 99% retention screen
describe this experimental setup.

- **Stability.** Test whether gamma 0.999 repeatedly reduces checkpoint
  drawdown across training seeds while retaining similar final biomass.
  Include the control and compare both fixed-policy outcomes and training
  returns.
- **Water and stress.** Test whether the water reductions at weights 0.3 and
  0.5 recur across seeds, and whether the accompanying rise in depletion
  persists within matched seasons. Track stress and drainage alongside biomass
  retention.
- **Sampling compensation.** Repeat the deterministic and seeded stochastic
  comparison around observed regressions to see whether the gap follows
  insufficient delivered irrigation and lower-bound action concentration.
  The 0.01 entropy result motivates measuring both raw samples and bounded
  actions where training logs expose them.

[protocol]: ../docs/stage-3-4-controlled-experiments.md
[suite]: ../results/suites/stage_3_4_20261130T023829Z_kqzb9huc/suite.json
[summary]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/experiment_summary.csv
[integrity]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/data_integrity.json
[matched]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/season_matched_comparisons.csv
[tradeoffs]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/reward_tradeoffs.csv
[periods]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/training_period_statistics.csv
[reward_plot]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/plots/reward/reward_engineering.png
[stability]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/learning_stability.csv
[gamma_plot]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/plots/discount/discount_irrigation_timing.png
[behavior]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/behavior_comparisons.csv
[entropy_plot]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/plots/entropy/entropy_regularization.png
[correlations]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/observation_action_correlations.csv
[sensitivity]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/policy_sensitivity.csv
[stochastic]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/stochastic_diagnostics.csv
[stochastic_plot]: ../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/plots/stochastic/baseline_stochastic.png
