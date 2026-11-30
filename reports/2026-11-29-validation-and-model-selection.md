# PPO validation and model selection · November 29, 2026

## Question and protocol

Can an archived PPO configuration use less irrigation while preserving
simulated dry biomass on a weather season absent from training? I evaluated
nine archived policies at 102,400 steps and four unchanged diagnostic
policies on 2024–2025. Every episode ran deterministically with evaluation
seed 42 and the same starting conditions. All 13 episodes reached maturity
after 100 days. The protocol required every training seed to retain at least
95% of the moisture-threshold policy's biomass. Eligible configurations
ranked by their unweighted mean irrigation across seeds. The threshold is
an experimental screen for this simulation. The protocol and input hashes
were saved before the first rollout. The irrigation tie tolerance was
(10^{-9}) mm, and the observed ranking required no tie-break.
[Frozen protocol][protocol] · [Frozen inputs][inputs] · [Integrity audit][audit]

## Individual validation outcomes

Return uses the original reward for every row. The archived outputs also
retain each policy's native reward and component totals. Stress days count
positive values of a simulated soil depletion proxy.

| Policy | Training seed | Irrigation (mm) | Biomass (t/ha) | Retention (%) | Stress days | Drainage (mm) | Reference return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 42 | 261.21 | 3.92657 | 100.0001 | 16 | 2.19 | 37.904 |
| Control | 123 | 253.35 | 3.92657 | 100.0001 | 47 | 0.64 | 37.590 |
| Control | 456 | 265.42 | 3.92654 | 99.9995 | 19 | 4.79 | 37.801 |
| Irrigation 0.3 | 42 | 255.26 | 3.92646 | 99.9975 | 46 | 1.78 | 37.412 |
| Irrigation 0.3 | 123 | 245.43 | 3.92543 | 99.9713 | 80 | 0.09 | 35.960 |
| Irrigation 0.3 | 456 | 256.11 | 3.92646 | 99.9973 | 48 | 3.21 | 37.438 |
| Irrigation 0.5 | 42 | 252.90 | 3.92628 | 99.9929 | 64 | 1.36 | 36.879 |
| Irrigation 0.5 | 123 | 243.84 | 3.92571 | 99.9782 | 88 | 0.04 | 35.913 |
| Irrigation 0.5 | 456 | 250.16 | 3.92601 | 99.9860 | 76 | 3.40 | 36.824 |
| Moisture threshold | — | 260.00 | 3.92656 | — | 27 | 1.01 | 37.718 |
| Fixed schedule | — | 340.00 | 3.92657 | — | 14 | 53.04 | 36.908 |
| No irrigation | — | 0.00 | 1.59875 | — | 99 | 0.00 | 4.469 |
| Excessive irrigation | — | 2,000.00 | 0.45317 | — | 0 | 1,712.07 | −5.468 |

The zero-irrigation episode has undefined biomass per mm of irrigation.
The zero recorded stress days under excessive irrigation coexist with
0.45317 t/ha biomass, illustrating the limited scope of the depletion proxy.
[Policy metrics][episodes] · [Validation outcomes figure][outcomes]

## Configuration eligibility and ranking

| Rank | Configuration | Seeds meeting the floor | Mean irrigation ± sample SD (mm) | Mean retention (%) | Minimum retention (%) | Mean stress days | Mean drainage (mm) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Irrigation 0.5 | 3/3 | 248.96 ± 4.64 | 99.9857 | 99.9782 | 76.0 | 1.60 |
| 2 | Irrigation 0.3 | 3/3 | 252.27 ± 5.93 | 99.9887 | 99.9713 | 58.0 | 1.70 |
| 3 | Control | 3/3 | 259.99 ± 6.12 | 99.9999 | 99.9995 | 27.3 | 2.54 |

**Irrigation weight 0.5 was selected.** It saved 11.04 mm (4.24%) on average
against the moisture-threshold heuristic, with savings of 7.10, 16.16, and
9.84 mm for seeds 42, 123, and 456. It saved 91.04 mm (26.78%) against the
fixed schedule. The selected policy's average simulated biomass per mm of
irrigation was 0.01577 t/ha/mm, compared with 0.01510 for the threshold
heuristic. [Ranking][ranking] · [Seed statistics][stats] · [Heuristic comparisons][heuristics]

The selected configuration incurred 37, 61, and 49 more stress days than
the threshold rule at seeds 42, 123, and 456. Mean drainage rose by 0.59 mm
relative to the threshold rule and fell by 0.94 mm relative to the control.
The selected policy's mean common-reference return was 36.539, compared with
37.718 for the threshold heuristic and 37.765 for the control. The result
supports a water-saving advantage under the chosen biomass constraint and
leaves an important stress disadvantage. Both penalties used less water than
their matched controls at all three seeds. Seed 123 used the least water and
experienced the most stress in every PPO configuration, so aggregate values
mask material variation in stress exposure.
[Matched PPO outcomes][matched] · [Biomass–irrigation figure][tradeoff]

## Development versus validation

The evaluated validation cycle from November 1 to February 8 received 0 mm
of precipitation and had 312.8 mm of reference ET. The three development
cycles received 6.9, 7.7, and 64.8 mm of precipitation, with reference ET of
322.9, 280.5, and 260.8 mm. Relative to each seed's own three-season
development mean, validation irrigation rose by 40.05–48.31 mm and final
biomass rose by 0.184–0.187 t/ha across the shortlist. All nine common
returns increased by 1.13–1.69 points. Stress and drainage changes varied
by seed. Mean daily irrigation fell by 0.11–0.28 mm in early growth and
rose by 0.61–0.73 mm in middle growth and 0.75–0.92 mm in late growth.
These are matched-policy weather contrasts. They leave the causes of the
differences open. [Weather summary][weather] · [Matched development outcomes][development] · [Stage timing][timing]

All nine policies exhibited intermittent irrigation, with 17–42 zero-water
decisions. Across the nine validation rollouts the contemporaneous
association between before-action soil water and applied irrigation was
negative (Pearson −0.50 to −0.32), while prior-day reference ET had a
positive association (+0.58 to +0.78). These signs agree with the
development observations. Rainfall inputs were constant in validation,
leaving rainfall response unidentifiable from these trajectories. The
associations combine policy decisions with the states produced by those
decisions. [Observation associations][behavior] · [Daily trajectories][daily] · [Development behavior][dev_behavior]

## Integrity, limitations, and Stage 4 readiness

The audits checked 888 archived policy rollout manifests for prior use of
unseen seasons and confirmed that 3,294 archived files remained byte
identical. Each PPO rollout replayed deterministically from its saved
checkpoint, with matching in-memory parameter hashes before and after
evaluation. The original seed-42 control predates embedded reward metadata,
so its verified archived run configuration and manifest establish its reward.
The 13 rollouts took about 2.0 seconds and the initial execution including
preflight, analysis, and plots took about 6.0 seconds. [Execution record][manifest] · [Integrity audit][audit]

This result covers three independently trained policies on one validation
season. Seed variability describes those policies under shared weather.
Dry biomass is a simulated outcome and depletion days are a simplified
proxy for one type of stress. The selection manifest pins the exact original
102,400-step checkpoints for all three seeds of irrigation weight 0.5.
That record is ready to supply all three policies for separate Stage 4
evaluation. The 2025–2026 season remains untested.
[Frozen selection][selection]

[protocol]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/selection_protocol.yaml
[inputs]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/frozen_inputs.json
[audit]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/data_integrity.json
[episodes]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/validation_policy_results.csv
[outcomes]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/plots/validation_outcomes.png
[ranking]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/model_selection_ranking.csv
[stats]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/validation_configuration_statistics.csv
[heuristics]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/heuristic_comparisons.csv
[matched]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/matched_configuration_comparisons.csv
[tradeoff]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/plots/biomass_irrigation.png
[weather]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/weather_by_season.csv
[development]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/development_validation_comparison.csv
[timing]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/development_validation_timing.csv
[behavior]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/observation_action_relationships.csv
[daily]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/plots/daily_trajectories.png
[dev_behavior]: 2026-11-29-ppo-reproducibility.md
[manifest]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/manifest.json
[selection]: ../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/selected_configuration.json
