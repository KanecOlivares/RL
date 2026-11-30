# PPO convergence investigation · November 29, 2026

## Method and execution

I examined the eleven archived checkpoints for each of four seed-42 PPO
configurations before restarting training. The fixed-input panel contains 74
observations drawn from the archived control trajectories, covering all three
training seasons, three growth stages, and a range of soil moisture and recent
weather. The four continuations added 409,600 steps and 400 PPO cycles in total.
Each reached 204,800 cumulative steps and contributed 30 new deterministic
rollouts. The analysis reused 132 original rollouts and assembled 252
checkpoint-season evaluations. Individual continuation training times ranged
from 122.1 to 137.2 seconds. The suite used up to three single-threaded CPU
workers shared with the fresh runs. [Methodology][method] · [Suite ledger][suite]

Each checkpoint at the restart boundary matched its parent policy parameters,
Adam state, and optimization counters. All new checkpoints represented completed
updates. Resumption started a new simulator episode and reseeded random streams,
so the results describe a resumed path. The original run directories were
verified against their pre-suite hashes. The fixed-input and trajectory
windows were computed before training, and the remaining archived sensitivity
curves were reconstructed from the original checkpoints while the workers ran.
[Initial checkpoint analysis][archive] · [Audit example][audit] · [Comparison manifest][manifest]

## Stability

Aggregate windows use a range tolerance of 1% for common return and biomass
and 5% for irrigation. For fixed-input and on-trajectory behavior, all three
adjacent mean absolute differences in a window must be below 0.5 mm. Each
table entry shows the number of consecutive passing windows ending at 204,800.
A count of one leaves persistence unresolved. [Window data][windows] · [Stability summaries][stability]

| Configuration | Common return | Total irrigation | Biomass | Fixed-input policy | Daily trajectory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 4 | 4 | 13 | 0 | 0 |
| Gamma 0.999 | 4 | 4 | 17 | 1 | 1 |
| Irrigation 0.3 | 0 | 10 | 14 | 10 | 1 |
| Irrigation 0.5 | 0 | 10 | 14 | 0 | 1 |

Control and gamma 0.999 maintained aggregate return stability from the window
ending at 174,080. The control's one fixed-input pass at 133,120 ended at the
next checkpoint. Gamma 0.999 first passed fixed-input stability at the final
window. Irrigation 0.3 sustained ten fixed-input passes beginning at 112,640,
but its two passing return windows ended with a failure at 204,800. Irrigation
0.5 never passed the aggregate return criterion, and its seven consecutive
fixed-input passes ended at 184,320. All four were partially stabilized under
the prespecified criteria. [Window figure][windowfig] · [Behavioral figure][behaviorfig]

Season-level results were stricter. Control and gamma 0.999 passed the final
aggregate return criterion but each exceeded 1% relative return range in
2022–2023. Both irrigation variants passed that criterion only in 2023–2024.
Every configuration exceeded the final fixed-input threshold on the 2021–2022
observations. All daily comparisons matched the full 100-day episodes by
season and date. In the last control transition, mean daily change was 0.54 mm
and a single-day change reached 12.65 mm. The final irrigation 0.3 transition
averaged 0.45 mm, with a 95th percentile of 3.04 mm. Stable totals can therefore
coexist with substantial differences in when irrigation occurs.
[Fixed-input changes][policy] · [Daily trajectory changes][trajectory]

## Value of additional training

Values are unweighted training-season means. Returns use the original reward,
including for the irrigation-penalty variants.

| Configuration | Steps | Return | Irrigation (mm) | Biomass (t/ha) | Stress days | Drainage (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 102,400 | 36.230 | 218.60 | 3.74223 | 18.7 | 4.95 |
| Control | 153,600 | 36.008 | 216.29 | 3.74220 | 30.3 | 7.12 |
| Control | 204,800 | 35.889 | 217.20 | 3.74216 | 36.7 | 7.38 |
| Gamma 0.999 | 102,400 | 36.093 | 215.32 | 3.74221 | 27.3 | 2.51 |
| Gamma 0.999 | 153,600 | 35.879 | 219.82 | 3.74216 | 32.0 | 10.29 |
| Gamma 0.999 | 204,800 | 36.017 | 219.23 | 3.74219 | 27.0 | 5.02 |
| Irrigation 0.3 | 102,400 | 35.827 | 210.68 | 3.74212 | 43.3 | 1.44 |
| Irrigation 0.3 | 153,600 | 35.681 | 206.14 | 3.74211 | 48.3 | 0.04 |
| Irrigation 0.3 | 204,800 | 35.830 | 209.05 | 3.74215 | 42.3 | 1.03 |
| Irrigation 0.5 | 102,400 | 35.444 | 206.59 | 3.74186 | 58.0 | 2.26 |
| Irrigation 0.5 | 153,600 | 35.528 | 204.09 | 3.74209 | 57.3 | 0.29 |
| Irrigation 0.5 | 204,800 | 35.652 | 207.24 | 3.74212 | 51.0 | 0.84 |

The largest adjacent drop in three-season mean return during continuation
occurred at the first new checkpoint in all four runs, ranging from 0.46
to 0.60 points. This pattern coincides with the restart. The experiment cannot
distinguish an effect of the boundary from variation in PPO updates. The
irrigation 0.5 policy gained 0.207 return points by the end, alongside seven
fewer stress days, 1.42 mm less drainage, and 0.66 mm additional irrigation.
It peaked at 35.793 at 163,840. Irrigation 0.3 finished about level on return
and saved 1.63 mm. Control and gamma 0.999 never exceeded their starting
mean reference returns during continuation. No continuation met the
predeclared 2-point regression threshold for a new stochastic diagnostic.
[Representative outcomes][anchors] · [Checkpoint history][history] · [Diagnostic rule][summary]

Across the two endpoints, control lower-action saturation rose from 47.7% to
53.3%, while irrigation 0.5 fell from 48.3% to 40.0%. Control early-stage
application increased from 3.32 to 3.49 mm/day and middle-stage application
decreased from 1.17 to 0.96 mm/day. Across all six controlled sensitivity
grids, endpoint prediction differences averaged 0.34 mm for control and
0.36 mm for gamma 0.999. On the soil-water grid alone those means were 1.19
and 1.25 mm, respectively, with individual changes above 5 mm. Small
changes in average outcomes hide changes in some observation responses.
[Stage timing][timing] · [Sensitivity curves][sensitivity] · [Outcome figure][outcomesfig]

## Limitations and later validation

These windows describe checkpointed policies on development weather at one
seed. They depend on the chosen tolerances, checkpoint spacing, fixed input
panel, and simulator. The continued policies share the original initialization
and pre-restart history. The data are compatible with a performance plateau
for the control and gamma variant while behavior remains variable. For later
validation, retain the original 102,400-step budget as the equal-budget
reference and use the multi-seed findings to choose which stress, drainage,
and behavior contrasts to carry forward. [Independent-seed investigation][repro]

[method]: ../docs/stage3/ppo-followup.md
[suite]: ../results/suites/stage_3_followup_20261130T025956Z_yc0lxtx3/suite.json
[archive]: ../results/suites/stage_3_followup_20261130T025956Z_yc0lxtx3/archive_analysis/convergence_windows.csv
[audit]: ../results/suites/stage_3_followup_20261130T025956Z_yc0lxtx3/audits/Control_42.json
[manifest]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/manifest.json
[windows]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/convergence_windows.csv
[stability]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/convergence_summary.csv
[windowfig]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/plots/convergence_windows.png
[behaviorfig]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/plots/behavioral_changes.png
[policy]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/policy_change_metrics.csv
[trajectory]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/trajectory_change_metrics.csv
[anchors]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/extended_training_comparison.csv
[history]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/learning_transitions.csv
[summary]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/analysis_summary.json
[timing]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/irrigation_timing.csv
[sensitivity]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/policy_sensitivity.csv
[outcomesfig]: ../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/plots/checkpoint_outcomes.png
[repro]: 2026-11-29-ppo-reproducibility.md
