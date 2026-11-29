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
No PPO training has been implemented.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.preprocess_weather
python -m pytest -q
python -m scripts.validate_environment
```

See [the implemented design and assumptions](docs/stage-1-environment.md),
[environment configuration](configs/environment.yaml), and
[diagnostic results](results/logs/2021-2022_summary.csv).

The incomplete 2020–2021 window is excluded without imputation. Training uses
2021–2024; validation uses 2024–2025; testing uses 2025–2026. The lettuce crop is a
published-parameter-based approximation with documented inherited defaults and
uncalibrated assumptions. Default maturity is 100 days, with a 120-day episode cap.

## Stage 2: Creation of the RL Agent

**Objective:** Establish a PPO agent capable of learning irrigation decisions through interaction with the environment.

- [ ] Implement PPO using Stable-Baselines3 and PyTorch.
- [ ] Connect the agent to the environment and verify observation and action compatibility.
- [ ] Establish initial training hyperparameters, observation scaling, and reproducible random seeds.
- [ ] Make reward weights and training parameters configurable.
- [ ] Run a short training experiment to verify that the agent can complete episodes, receive rewards, and update its policy.
- [ ] Implement model saving, loading, and checkpointing.

**Deliverable:** A functioning PPO training pipeline and an initial saved agent. Performance optimization is not the priority at this stage.

## Stage 3: Training, Logging & Visualization

**Objective:** Understand how the agent learns, how its irrigation decisions evolve, and what may explain its behavior.

### Training

- [ ] Train across multiple historical growing seasons, reserving separate seasons for validation and final testing.
- [ ] Establish an initial PPO configuration as the reference experiment.
- [ ] Record intermediate checkpoints to compare early, intermediate, and late policies.
- [ ] Experiment with reward weights and selected PPO hyperparameters using validation seasons; change one major factor at a time where practical.
- [ ] Record configuration, data split, seed, and results for every experiment.

### Logging

Use structured daily and episode-level logs (CSV or similar) and TensorBoard for training diagnostics.

| Daily simulation logs | Episode / training logs |
| --- | --- |
| Date, weather, growth stage | Episode return and reward components |
| Soil water before and after action | Total irrigation and final simulated growth |
| Irrigation action (mm) | Water-stress days and total drainage |
| Growth increment, stress, drainage | PPO policy/value losses, entropy, approximate KL |
| Individual reward components | Training steps, seed, checkpoint and run ID |

### Visualization

- [ ] Plot episode rewards against training steps to observe learning progression.
- [ ] Plot total irrigation, final growth, and stress days throughout training.
- [ ] Plot daily irrigation decisions alongside rainfall, soil water, and evapotranspiration.
- [ ] Plot individual reward components to identify what drives changes in total reward.
- [ ] Compare early, intermediate, and late checkpoints on the same validation weather and soil conditions.
- [ ] Visualize irrigation versus growth to identify the water–growth trade-off.

### Behavioral Analysis

Investigate the following questions rather than relying solely on increasing rewards:

- Is the agent learning to irrigate less while maintaining growth?
- Does irrigation change when soil moisture is low or weather conditions change?
- Does the agent adapt its behavior across growth stages?
- Is the agent applying water unnecessarily, exploiting the reward function, or settling on a nearly constant action?
- Which reward components appear to encourage or discourage these behaviors?

Use controlled validation rollouts that vary one observation or weather condition at a time, where physically meaningful, and compare reward-weight experiments to test possible explanations. Correlations and plots alone do not establish why a policy behaves a certain way.

**Deliverable:** Trained model checkpoints, reproducible experiment logs, learning curves, and a documented analysis of the agent's behavior.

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
│   └── utils/          # Logging, metrics and data utilities
├── scripts/             # Data preparation, training and evaluation
├── tests/               # Environment and pipeline validation
├── experiments/         # Run configurations and analysis notes
└── results/
    ├── models/          # Saved policies and checkpoints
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

Stage 1 parameters, season splits, irrigation limits, and reward weights are documented in `configs/` and the Stage 1 implementation guide. Later training budgets and infrastructure remain planned work.
