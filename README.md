# Intelligent Irrigation Scheduling Using Reinforcement Learning

CS 175 — Project Development Roadmap

## Project Overview

This project investigates whether a reinforcement learning agent can learn to schedule irrigation for lettuce while reducing water consumption without significantly sacrificing simulated plant growth.

A single Proximal Policy Optimization (PPO) agent will interact with a custom Gymnasium environment built around AquaCrop-OSPy and historical weather data from Yuma, Arizona. The agent will determine how much water to apply each day and receive feedback based on simulated plant growth, irrigation consumption, water stress, and drainage.

The goal is not only to train an agent, but also to investigate its learning progression, understand its irrigation behavior, and compare its performance against traditional irrigation strategies.

**Research question:** How much irrigation can be reduced before simulated lettuce growth begins to suffer significantly?

## Stage 1: Gymnasium Environment — Implemented

AquaCrop 3.1.2 now drives a daily `IrrigationEnv` with validated AZMet weather,
configurable rewards, strict season splits, and four diagnostic irrigation policies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.preprocess_weather
python -m pytest -q
python -m scripts.validate_environment
```

See [the implemented design and assumptions](docs/stage1/stage-1-environment.md),
[environment configuration](configs/environment.yaml), and
[diagnostic results](results/logs/2021-2022_summary.csv).

The incomplete 2020–2021 window is excluded without imputation. Training uses
2021–2024; validation uses 2024–2025; testing uses 2025–2026. The lettuce crop is a
published-parameter-based approximation with documented inherited defaults and
uncalibrated assumptions. Default maturity is 100 days, with a 120-day episode cap.

## Stage 2: PPO Infrastructure

Stable-Baselines3 PPO trains a continuous irrigation policy against the Stage 1
environment. The baseline uses separate two-layer actor and critic networks with
64 Tanh units per layer. The configuration in [configs/ppo.yaml](configs/ppo.yaml)
defaults to seed 42, one CPU environment, and two 1,024-step optimization cycles.

Use Python 3.12.2 for the verified setup. Install the dependencies above, then
run from the repository root.

```sh
python -m scripts.train --config configs/ppo.yaml
python -m pytest -q
```

Each run writes its effective configuration, learning metrics, trajectories,
checkpoints, and plots under `results/experiments/`. See the
[Stage 2 guide](docs/stage2/stage-2-agent.md) for evaluation, resuming training,
TensorBoard, and metric definitions.

## Stage 3: PPO baseline training and analysis

Stages 3.1–3.3 ran the seed-42 CPU control for 102,400 training steps and
evaluated 11 fixed checkpoints on the same three complete training seasons.
The analysis compares sampled training episodes, deterministic checkpoint
rollouts, and the four compatible Stage 1 diagnostic policies. It also
measures how deterministic actions respond to changes in each observation.

```sh
python -m scripts.train --config configs/experiments/ppo_baseline_v1.yaml
# Set RUN to the directory printed by the training command.
python -m scripts.evaluate_checkpoints --run "$RUN"
python -m scripts.analyze_experiment --run "$RUN"
```

Run the last command alone to regenerate figures and tables from an existing
run and its recorded evaluation batch. See the
[Stage 3 protocol](docs/stage3/stage-3-experiments.md) for commands, schemas, and
metric definitions, and the [baseline research report](reports/2026-11-29-ppo-baseline-v1.md)
for measured findings.

### Stage 3.4: Controlled experiments

Seven fresh seed-42 runs vary one coefficient at a time: irrigation penalty,
discount factor, or entropy regularization. The comparison uses the archived
PPO baseline and Stage 1 diagnostics, the same three training seasons, and
the original reward to score every policy on a common scale.

```sh
SUITE=results/suites/stage_3_4_20261130T023829Z_kqzb9huc
python -m scripts.compare_experiments --suite "$SUITE"
```

See the [protocol](docs/stage3/stage-3-4-controlled-experiments.md) for the full
execution interface and the [research report](reports/2026-11-29-ppo-controlled-experiments.md)
for results and follow-up hypotheses.

### Stages 3.4b and 3.5: Convergence and reproducibility

The follow-up extends the four seed-42 policies to 204,800 steps and compares
each configuration across seeds 42, 123, and 456 at the original 102,400-step
budget. The [follow-up guide](docs/stage3/ppo-followup.md) documents the suite,
regeneration commands, and stability criteria. See the
[convergence report](reports/2026-11-29-ppo-convergence.md) and
[reproducibility report](reports/2026-11-29-ppo-reproducibility.md) for results.

### Stage 3.6: Validation and model selection

The 2024–2025 validation study used nine archived 102,400-step PPO policies
and four diagnostic rules. Irrigation weight 0.5 ranked first among the
configurations that met the per-seed biomass floor. The
[validation guide](docs/stage3/ppo-validation.md) describes regeneration, and
the [validation report](reports/2026-11-29-validation-and-model-selection.md)
documents the water savings, higher depletion-proxy stress, and frozen selection.

## Stage 4: Evaluation & Experimentation

**Objective:** Determine whether the learned irrigation policy is beneficial relative to traditional strategies.

Compare four policies:

1. No irrigation — reference condition.
2. Fixed schedule — predetermined irrigation intervals and amounts.
3. Moisture threshold — irrigation when soil water falls below a defined threshold.
4. PPO — learned irrigation policy.

- [ ] Configure baseline policies using training or validation conditions, not final test results.
- [ ] Evaluate all policies on identical held-out weather seasons, crop parameters, and initial soil conditions.
- [ ] Repeat PPO training with multiple seeds where feasible and report variability across runs and seasons.
- [ ] Compare total irrigation (mm), final simulated growth, water-stress days, and growth per unit of irrigation.
- [ ] Report growth per unit of irrigation as undefined when irrigation is zero; report rainfall separately for context.
- [ ] Quantify water savings and growth differences relative to the fixed and threshold baselines.
- [ ] Identify conditions where PPO performs better or worse than the baselines.
- [ ] Summarize results, limitations, and potential improvements.

**Deliverable:** Comparative plots, a results table, and a conclusion supported by the experiments, including negative or inconclusive findings.

## Proposed Repository Structure

```text
intelligent-irrigation/
├── README.md
├── requirements.txt
├── configs/             # Environment, reward and PPO settings
├── data/                # Historical weather data
├── src/
│   ├── environment/    # Gymnasium and crop simulator integration
│   ├── agents/         # PPO and baseline irrigation policies
│   └── analysis/       # Experiment integrity, statistics and figures
├── scripts/             # Data preparation, training and evaluation
├── tests/               # Environment and pipeline validation
├── reports/             # Dated research findings
└── results/
    ├── experiments/     # Run configuration, logs, policies and analysis
    ├── logs/            # Daily and episode-level records
    └── plots/           # Training and evaluation figures
```

## Technology Stack

- Python — primary programming language
- Gymnasium — reinforcement learning environment interface
- AquaCrop-OSPy — crop and soil-water simulation
- AZMet Yuma Valley — historical daily weather data
- Stable-Baselines3 and PyTorch — PPO implementation and training
- NumPy and pandas — data processing and analysis
- Matplotlib and TensorBoard — visualization and training diagnostics
- Git and GitHub — version control

## Scope and Limitations

The project is limited to simulated lettuce growth under historical Yuma weather conditions. Simulated growth is not measured crop yield, and results may not transfer to agricultural fields without calibration and real-world validation. PPO is not assumed to outperform traditional irrigation strategies.

Stage 1 parameters, season splits, irrigation limits, and reward weights are documented in `configs/` and the Stage 1 implementation guide. Stage 3 covers longer experiments and analysis of learned behavior.
