# Lettuce irrigation research analysis

On three historical Yuma development seasons, PPO learned to use substantially less water than a fixed schedule. Its strongest practical benchmark was a simple moisture-threshold rule. The final PPO control applied 218.6 mm versus 216.7 mm for that rule, with nearly identical simulated biomass. Stronger water penalties saved irrigation across matched training seeds while exposing the crop to more depletion days. A higher discount factor reduced a conspicuous regression at the original seed and made learning substantially less stable at another. Additional resumed training delivered limited gains and left daily policies variable. [Matched benchmarks][benchmarks] · [Matched seed effects][seed-effects] · [Continuation outcomes][continuation]

The quantitative scope is simulated above-ground dry biomass and irrigation on development weather. The 2024–2025 validation and 2025–2026 test windows are available in the weather data. The archive contains no policy outcomes for either window. [Weather split and completeness record][weather]

## Reports

| Report | Contents |
| --- | --- |
| [01 · Project journey](01-project-journey.md) | Design choices, early failures, and what motivated each experiment |
| [02 · Experimental analysis](02-experimental-analysis.md) | Audit, training progression, benchmarks, all seven interventions, continuation, and seed repeatability |
| [03 · Learned policy](03-learned-policy.md) | Timing, frequency, soil and weather response, and stochastic diagnostics |
| [04 · Research story](04-research-story.md) | Seven-chapter narrative for a paper or presentation |
| [05 · Findings and limitations](05-findings-and-limitations.md) | Evidence, open hypotheses, and recommended experiments |
| [06 · Experiment registry](06-experiment-registry.md) | Every archived training run and diagnostic regimen with outcome and provenance links |

## Figures

Captions, documented sources, and limitations accompany the figures in the linked reports.

| Figure | Files | Caption and interpretation |
| --- | --- | --- |
| 1 · Sampled learning and fixed checkpoints | [PNG](figures/01-learning-and-checkpoints.png) · [SVG](figures/01-learning-and-checkpoints.svg) | [Learning analysis](02-experimental-analysis.md#learning-rate-variance-and-checkpoint-regressions) |
| 2 · Water and dry biomass | [PNG](figures/02-water-and-biomass.png) · [SVG](figures/02-water-and-biomass.svg) | [Benchmark comparison](02-experimental-analysis.md#development-benchmarks) |
| 3 · Controlled effects | [PNG](figures/03-controlled-effects.png) · [SVG](figures/03-controlled-effects.svg) | [One-factor experiments](02-experimental-analysis.md#seven-one-factor-experiments) |
| 4 · Seasonal decisions | [PNG](figures/04-seasonal-decisions.png) · [SVG](figures/04-seasonal-decisions.svg) | [Policy timing](03-learned-policy.md#timing-depends-on-crop-age-and-weather) |
| 5 · Seed reliability | [PNG](figures/05-seed-reliability.png) · [SVG](figures/05-seed-reliability.svg) | [Equal-budget experiments](02-experimental-analysis.md#seed-repeatability-weather-dependence-and-generalization) |
| 6 · Resumed training | [PNG](figures/06-resumed-training.png) · [SVG](figures/06-resumed-training.svg) | [Continuation outcomes](02-experimental-analysis.md#continued-training-and-stability) |

## Reproduce the analysis files

Run from the repository root with the existing environment or a Python installation with NumPy, pandas, and Matplotlib. The analysis was reproduced using Python 3.12, pandas 3.1.1, and Matplotlib 3.11.2. The scripts read the pinned archive paths beginning in `results/`. The audit and summaries print their results. The other two commands write the registry and 300 DPI PNG and vector SVG files in this report directory.

```sh
.venv/bin/python scripts/research-analysis/archive.py
.venv/bin/python scripts/research-analysis/summaries.py
.venv/bin/python scripts/research-analysis/registry.py
.venv/bin/python scripts/research-analysis/figures.py
```

[Analysis scripts](../../../scripts/research-analysis) · [Experiment registry](06-experiment-registry.md)

[benchmarks]: ../../../results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf/season_matched_comparisons.csv
[seed-effects]: ../../../results/comparisons/stage_3_5_20261130T031014Z_417ttv9h/matched_configuration_differences.csv
[continuation]: ../../../results/comparisons/stage_3_4b_20261130T031012Z_51i60jpj/extended_training_comparison.csv
[weather]: ../../../data/processed/quality_report.json
