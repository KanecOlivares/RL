# PPO multi-seed reproducibility · November 29, 2026

## Method and execution

I compared four PPO configurations at 102,400 steps using seeds 42, 123,
and 456. The comparison reused the four original seed-42 runs and added
eight fresh runs for 819,200 environment steps and 800 PPO updates. Each
fresh run contributed 33 deterministic evaluations. The 396 checkpoint-season
rows include 132 archived evaluations. Initial policy tensors matched across
configurations within each seed and differed across the three seeds. Season
sampling frequencies matched across configurations within each seed and are
recorded in the run manifests. The full twelve-run suite took 585.6 seconds
elapsed through training, deterministic evaluation, and auditing. The two
analyses, including 180 targeted stochastic rollouts and the figures, took
31.1 seconds more. The raw-file checks covered 521 original and 1,380 new
files. [Methods][method] · [Suite ledger][suite] · [Initialization hashes][initials] · [Analysis manifest][manifest]

Each outcome below is an unweighted mean across the same three training
seasons for one trained policy. Variability is summarized across the three
independent seeds using sample SD. The weather seasons remain matched
within each seed. Common-reference return re-scores all variants under the
original reward. [Seed outcomes][seed] · [Season outcomes][season] · [Descriptive statistics][stats]

| Configuration | Seed | Reference return | Irrigation (mm) | Biomass (t/ha) | Stress days | Drainage (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 42 | 36.230 | 218.60 | 3.74223 | 18.7 | 4.95 |
| Control | 123 | 36.026 | 208.15 | 3.74223 | 37.7 | 0.99 |
| Control | 456 | 36.112 | 225.37 | 3.74219 | 18.3 | 12.69 |
| Gamma 0.999 | 42 | 36.093 | 215.32 | 3.74221 | 27.3 | 2.51 |
| Gamma 0.999 | 123 | 36.187 | 212.61 | 3.74224 | 27.3 | 1.78 |
| Gamma 0.999 | 456 | 31.439 | 209.06 | 3.59454 | 66.0 | 2.89 |
| Irrigation 0.3 | 42 | 35.827 | 210.68 | 3.74212 | 43.3 | 1.44 |
| Irrigation 0.3 | 123 | 34.833 | 197.12 | 3.74110 | 64.7 | 0.00 |
| Irrigation 0.3 | 456 | 35.877 | 213.68 | 3.74143 | 36.3 | 7.67 |
| Irrigation 0.5 | 42 | 35.444 | 206.59 | 3.74186 | 58.0 | 2.26 |
| Irrigation 0.5 | 123 | 34.754 | 197.09 | 3.74076 | 70.3 | 0.31 |
| Irrigation 0.5 | 456 | 35.394 | 208.10 | 3.73927 | 57.3 | 6.35 |

## H1 · Discount factor and learning stability

The gamma 0.999 drawdown benefit was seed-dependent. Maximum drawdown on
the three-season mean was 1.19 versus 7.23 for seed 42 and 0.55 versus 0.88
for seed 123. It reversed at seed 456, where gamma 0.999 drew down 13.93 points
and the control drew down 0.54. Season by season, gamma 0.999 reduced drawdown
in all three seed-42 comparisons, two seed-123 comparisons, and none of the
seed-456 comparisons. Its seed-456 largest adjacent mean loss was 13.15
points, and it finished 4.67 points below the seed-matched control. Mean
biomass fell by 0.148 t/ha and stress increased by 47.7 days in that
comparison. [Individual learning curves][curves] · [Weather-matched drawdown][gamma]

The control's seed-42 drawdown recovered its previous peak at 92,160 steps.
Gamma 0.999 finished below its preceding peak after each seed's maximum
aggregate drawdown. The seed-123 control first passed the aggregate 1%
return criterion at 51,200 and gamma 0.999 at 61,440. Both subsequently fell
outside the criterion. At seed 456 the control first passed at 40,960,
while gamma 0.999 had no passing aggregate windows. No seed/configuration
pair passed the final aggregate return window at the equal budget. The
control's final mean return was 36.123 with across-seed SD 0.102, compared
with 34.573 and SD 2.715 for gamma 0.999. Similar final results for seeds
42 and 123 masked the third seed's different learning progression.
[Learning and recovery records][learn] · [Outcome figure][outcomesfig]

## H2 · Water, biomass, and stress

Higher irrigation penalties reduced mean irrigation for every seed. Relative
to the control, the 0.3 penalty saved 7.91–11.69 mm across seed means, and the
0.5 penalty saved 11.06–17.27 mm. Within individual seed-season comparisons,
irrigation was lower in eight of nine pairs at weight 0.3 and nine of nine at
0.5. Seed 123 used nearly the same average irrigation at 0.3 and 0.5
(197.12 and 197.09 mm). The 0.5 variant also applied 2.90–30.38 mm less
irrigation than the moisture-threshold heuristic in all nine matched
seed-season pairs. [Matched outcomes][matched] · [Threshold comparisons][threshold]

Both variants retained at least 99.87% of the matched control biomass in
every pair, with a larger stress burden. Seed mean stress days rose from
24.9 for the control to 48.1 and 61.9 for weights 0.3 and 0.5. Irrigation
efficiency increased from 0.01812 to 0.01903 and 0.01931 t/ha/mm across seeds.
Mean drainage fell from 6.21 mm to 3.04 and 2.97 mm, but the drainage ordering
between penalties varied by season and seed. Both variants had lower
common-reference return in all nine matched pairs. The water savings and
stress trade-off recurred more consistently than the exact drainage ranking.
[Seed-matched differences][matchedfig] · [Season variability][seasonstats]

## H3 · Similar outcomes and different decisions

Control final return varied by just 0.204 points across the three seed
means. On the same observations, its seed pairs differed by 0.71–1.47 mm
on average, with a largest single difference of 9.94 mm. Its date-matched
trajectory differences averaged 0.44–1.46 mm across seed pairs. The highest
penalty had the smallest range of pooled pairwise fixed-input means among
the configurations (0.47–0.81 mm), with individual date-matched differences
as large as 18.41 mm. Similar outcomes leave substantial room for different
daily decisions. [Fixed-input comparisons][policy] · [Trajectory comparisons][trajectory] · [Shared predictions][predictionfig]

Gamma 0.999 seeds 42 and 123 were 0.34 mm apart on average on fixed
observations. Comparisons involving seed 456 were 1.99–2.25 mm apart with
a maximum of 14.84 mm. The seed-456 policy averaged 2.71 mm/day early and
1.58 mm/day in the middle stage, versus 3.29 and 1.08 at seed 42. It reached
lower saturation on 7.3% of evaluation days, versus 45.3% at seed 42.
The mean season-level Pearson association with before-action soil water
was −0.77 for seed 456, versus −0.18 at seed 42. Across all configurations
the mean season-level rainfall associations were negative, but varying
rainfall while holding other inputs fixed produced different seed-level
responses. The largest gamma 0.999 seed-pair differences on the shared
rainfall grid stayed below 0.74 mm, while the largest control difference
reached 18.96 mm. These perturbations may include observation combinations
rarely or never encountered during evaluation. [Timing and rainfall response][timing] · [Observation associations][associations] · [Sensitivity comparisons][sensitivity]

## Targeted stochastic diagnostics

Four fresh runs met the predeclared 2-point adjacent-loss trigger, producing
180 rollouts across the affected checkpoints, their neighbors, and five
evaluation seeds. In each triggering season, all five sampled rollouts
outscored the deterministic focal checkpoint. The most pronounced case was
gamma 0.999, seed 456, at 61,440 steps in 2021–2022. Sampling increased mean
return from 15.41 to 35.51, irrigation from 167.2 to 312.1 mm, and biomass
from 2.57 to 3.79 t/ha. Stress decreased from 98 to 20.4 days and drainage
increased from 0 to 74.0 mm. The three irrigation-penalty diagnostics showed
the same direction for return, irrigation, stress, and drainage in their
triggering seasons. This supports sampling compensation in those frozen
policies. Stochastic evaluation cannot identify what caused the optimizer
to reach a regressed policy. [Selection and seeds][summary] · [Stochastic results][stochastic]

## Limits and candidates for validation

Three training seeds provide preliminary evidence. The nine matched
seed-season observations describe conditional outcomes on shared weather and
support no formal significance claims. Checkpoints and daily observations
also share training and simulator histories. These findings concern simulated
biomass and a depletion-proxy stress measure.

For later validation, retain the control as the reference and both irrigation
weights as water-versus-stress candidates. Weight 0.5 provides the broader
water-saving contrast, while 0.3 provides a lower-stress compromise. Retain
gamma 0.999 as a seed-sensitive comparison for evaluating the instability
finding.
The primary comparison used the original budget, and the continuation
experiment reports the evidence for spending additional training steps
separately. [Continuation results][convergence]

[method]: ../docs/stage3/ppo-followup.md
[suite]: ../results/suites/stage_3_followup_20261130T025956Z_yc0lxtx3/suite.json
[manifest]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/manifest.json
[initials]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/initial_policy_fingerprints.csv
[seed]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/seed_level_results.csv
[season]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/season_level_results.csv
[stats]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_statistics.csv
[curves]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/plots/seed_learning_curves.png
[gamma]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/matched_learning_stability.csv
[learn]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/learning_stability.csv
[outcomesfig]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/plots/seed_outcomes.png
[matched]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/matched_configuration_differences.csv
[threshold]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/matched_threshold_outcomes.csv
[matchedfig]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/plots/seed_matched_differences.png
[seasonstats]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_season_statistics.csv
[policy]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_policy_differences.csv
[trajectory]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_trajectory_differences.csv
[predictionfig]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/plots/shared_policy_predictions.png
[timing]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/irrigation_timing.csv
[associations]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/observation_action_relationships.csv
[sensitivity]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/cross_seed_sensitivity_differences.csv
[summary]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/reproducibility_summary.json
[stochastic]: ../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/stochastic_comparison.csv
[convergence]: 2026-11-29-ppo-convergence.md
