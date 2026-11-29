# Stage 1: Implement the Gymnasium Irrigation Environment

## Project Overview

This project investigates intelligent irrigation scheduling using reinforcement learning. The objective is to train a PPO agent capable of reducing irrigation water consumption while maintaining simulated lettuce growth.

The primary research focus is reinforcement learning, reward engineering, training progression, agent behavior, and policy evaluation. The agricultural simulation is only intended to provide a meaningful environment for the agent.

Prioritize simplicity, readability, modularity, and reproducibility. Avoid unnecessary abstractions and overengineering.

Read the existing README.md before making changes.

## Scope

Implement Stage 1 only: the custom Gymnasium environment and its supporting data pipeline.

Do not implement or train the PPO agent yet. That will be part of Stage 2.

## 1. Weather Data

I have downloaded historical daily weather data from the Arizona Meteorological Network (AZMet).

- Station: Yuma Valley, Arizona.
- Start date: January 1, 2020.
- End date: November 27, 2026.
- Temporal resolution: Daily.
- Format: CSV.

Inspect the existing dataset in the repository before implementing preprocessing. Do not assume the original column names or units.

Create a preprocessing script that produces an AquaCrop-compatible weather DataFrame with the following columns:

- Date: datetime
- MinTemp: Celsius
- MaxTemp: Celsius
- Precipitation: mm/day
- ReferenceET: mm/day

Prefer standardized short-reference ET if multiple reference ET variables are available, and document the selected column.

Preprocessing requirements:

- Preserve the original dataset.
- Convert units where necessary.
- Sort records chronologically.
- Check for missing dates, invalid measurements, and duplicate records.
- Do not silently fabricate missing weather measurements.
- Handle zero reference ET according to AquaCrop's requirements.
- Save processed weather data locally.
- Identify complete growing windows, including the day preceding planting for the initial weather observation.

Use the following initial chronological splits:

- Training: November 2020 through the 2023–2024 growing season.
- Validation: 2024–2025 growing season.
- Testing: 2025–2026 growing season.

Validate data completeness before using these splits.

## 2. Simulation Engine

Use AquaCrop-OSPy as the agricultural simulation engine.

AquaCrop should be responsible for:

- Soil water balance.
- Root development.
- Crop growth.
- Biomass accumulation.
- Evapotranspiration.
- Water stress responses.
- Drainage.

Do not independently recreate these agricultural calculations.

Reference documentation:

https://aquacropos.github.io/aquacrop/

Dynamic irrigation example:

https://aquacropos.github.io/aquacrop/notebooks/AquaCrop_OSPy_Notebook_2/

Inspect the installed AquaCrop version and verify the relevant interfaces before implementation. Pin the working dependency version.

## 3. Crop Configuration

The target crop is lettuce.

Keep the crop configuration as simple as possible.

- Planting date: November 1.
- Maximum episode length: 120 days.
- Target maximum root depth: approximately 0.4 meters, subject to crop parameter compatibility.
- Crop performance metric: above-ground dry biomass.
- No nutrient deficiencies or crop diseases.
- Identical crop parameters across all episodes.

First check whether the installed AquaCrop version provides a suitable lettuce parameter set.

If not, create a custom lettuce configuration based on an existing published AquaCrop lettuce parameterization.

Suggested reference:

https://www.mdpi.com/2073-4441/10/5/666

Inspect Table 5 for numerical parameter values. Clearly document any adaptations, differences in climate, unit conversions, inherited defaults, and assumptions.

Do not silently substitute an unrelated crop or invent agricultural parameters. If a complete scientifically calibrated configuration is unavailable, use a clearly documented simplified lettuce approximation with explicit assumptions.

Do not attempt full agricultural calibration.

The objective is a functional lettuce-like simulation for reinforcement learning, not a production-ready agricultural model.

## 4. Soil Configuration

Use AquaCrop's existing ClayLoam soil preset.

- Soil type: ClayLoam.
- Field capacity: AquaCrop default.
- Permanent wilting point: AquaCrop default.
- Saturation: AquaCrop default.
- Hydraulic conductivity: AquaCrop default.
- Initial soil moisture: Field capacity.
- Single homogeneous field.
- No groundwater influence.
- Irrigation efficiency: 100%.
- No soil variability.

Do not implement a custom soil physics model.

## 5. Gymnasium Environment

Implement a custom environment named IrrigationEnv that inherits from gymnasium.Env.

Implement the standard Gymnasium interface:

- `__init__()`
- `reset(seed=None, options=None)`
- `step(action)`
- `close()`

The environment must be compatible with Stable-Baselines3.

One environment step represents one simulated day.

One episode represents one lettuce growing cycle.

### Observation Space

Use a continuous six-dimensional NumPy float32 observation vector.

The observation order must remain consistent:

| Index | Observation | Normalization |
|---|---|---|
| 0 | Available root-zone soil water fraction | 0–1 |
| 1 | Growing cycle progression | Elapsed days / 120 |
| 2 | Canopy cover | 0–1 |
| 3 | Previous day's mean temperature | Temperature / 40 |
| 4 | Previous day's precipitation | Precipitation / 20 |
| 5 | Previous day's reference ET | Reference ET / 10 |

Define the observation space using:

```python
spaces.Box(
    low=np.array([0, 0, 0, -np.inf, 0, 0], dtype=np.float32),
    high=np.array([1, 1, 1, np.inf, np.inf, np.inf], dtype=np.float32),
    dtype=np.float32,
)
```

Calculate available root-zone soil water fraction using root-zone depletion and total available water:

```python
soil_water_fraction = np.clip(
    1.0 - depletion / total_available_water,
    0.0,
    1.0,
)
```

Verify the units and meaning of the underlying AquaCrop variables.

Handle uninitialized or zero total available water appropriately during reset. At field capacity, the initial available water fraction should be 1.

Do not expose future weather information to the agent.

### Action Space

Use a single continuous normalized irrigation action.

```python
spaces.Box(
    low=-1.0,
    high=1.0,
    shape=(1,),
    dtype=np.float32,
)
```

Convert the action to irrigation depth:

```python
irrigation_mm = ((action[0] + 1.0) / 2.0) * max_irrigation_mm
```

Default maximum irrigation: 20 mm/day.

Examples:

- Action -1.0: 0 mm.
- Action 0.0: 10 mm.
- Action 1.0: 20 mm.

Validate action shape, range, and finite values.

Keep maximum irrigation configurable.

### State Transitions

For every environment step:

1. Receive the normalized action.
2. Convert the action to irrigation depth.
3. Apply irrigation to AquaCrop.
4. Advance AquaCrop exactly one simulated day.
5. Retrieve updated simulation state.
6. Calculate daily biomass change.
7. Calculate the reward.
8. Construct the next observation.
9. Determine whether the episode has ended.
10. Return observation, reward, terminated, truncated, and info.

Use AquaCrop's dynamic irrigation capabilities.

Investigate irrigation method 5 and the official example that modifies irrigation depth between daily simulation steps.

The AquaCrop model should be initialized only once per episode. Do not restart or rerun the entire simulation on each environment step.

Isolate any necessary access to AquaCrop private attributes in a small adapter module.

Verify that changing the irrigation action actually changes the irrigation applied by AquaCrop.

### Reward Function

Use the following initial reward function:

```python
growth_reward = growth_weight * (
    biomass_change_t_ha / biomass_scale_t_ha
)

irrigation_penalty = irrigation_weight * (
    actual_irrigation_mm / max_irrigation_mm
)

depletion_fraction = 1.0 - soil_water_fraction

water_stress = np.clip(
    (depletion_fraction - stress_threshold)
    / (1.0 - stress_threshold),
    0.0,
    1.0,
)

stress_penalty = stress_weight * water_stress

reward = (
    growth_reward
    - irrigation_penalty
    - stress_penalty
)
```

Initial configuration:

```yaml
reward:
  growth_weight: 1.0
  irrigation_weight: 0.1
  stress_weight: 0.2
  biomass_scale_t_ha: 0.1
  stress_threshold: 0.3
```

The water stress calculation is a simplified depletion-based proxy for reward engineering, not a replacement for AquaCrop's internal crop stress calculations.

Confirm AquaCrop's biomass units and convert to tonnes per hectare before calculating the reward.

Use actual applied irrigation rather than requested irrigation when calculating the irrigation penalty.

Log the individual reward components separately.

All reward coefficients must be configurable without modifying the environment source code.

### Reset and Episode Termination

On reset:

- Initialize the random number generator using Gymnasium's standard seeding mechanism.
- Select a growing season from the configured dataset split.
- Support explicitly selecting a season through reset options.
- Create a fresh AquaCrop model.
- Initialize soil moisture at field capacity.
- Reset all cumulative metrics.
- Return the initial observation and info dictionary.

End the episode when the crop reaches maturity or the simulation naturally completes.

Return truncated=True if the configured 120-day limit is reached before natural crop completion.

Prevent further simulation steps after the episode ends until reset is called.

Never randomly select validation or testing seasons during training.

## 6. Logging

Return detailed daily metrics through the Gymnasium info dictionary.

Include:

- Date.
- Season.
- Day of growing cycle.
- Requested irrigation depth.
- Actual irrigation applied.
- Cumulative irrigation.
- Precipitation.
- Reference evapotranspiration.
- Available soil water fraction.
- Root-zone depletion.
- Canopy cover.
- Biomass.
- Daily biomass change.
- Water stress proxy.
- Drainage.
- Growth reward.
- Irrigation penalty.
- Stress penalty.
- Total reward.
- Episode termination reason.

Use consistent units and document them.

Keep logging independent of the learning algorithm.

These metrics will later be used to visualize and investigate the agent's behavior throughout training.

Do not implement a complex monitoring infrastructure. CSV output is sufficient for Stage 1.

## 7. Repository Structure

Follow the existing repository structure where possible. The suggested structure is:

```text
intelligent-irrigation/
├── README.md
├── requirements.txt
├── configs/
│   ├── crop.yaml
│   └── environment.yaml
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   └── stage-1-environment.md
├── src/
│   └── environment/
│       ├── __init__.py
│       ├── irrigation_env.py
│       ├── aquacrop_adapter.py
│       └── weather.py
├── scripts/
│   ├── preprocess_weather.py
│   └── validate_environment.py
├── tests/
│   └── test_environment.py
└── results/
    ├── logs/
    └── plots/
```

Do not introduce additional abstractions unless necessary.

## 8. Environment Validation

Before considering Stage 1 complete, implement a validation script that runs four simple irrigation policies:

1. No irrigation: 0 mm every day.
2. Excessive irrigation: 20 mm every day.
3. Fixed schedule: 10 mm every three days.
4. Moisture threshold: apply 10 mm when the available soil water fraction falls below 0.7.

These are preliminary diagnostic policies, not optimized agricultural irrigation schedules.

All policies must run under identical weather, crop, and initial soil conditions.

Use a training season for development and validation of the environment. Preserve held-out testing seasons for final evaluation.

Save daily simulation logs and generate the following plots using Matplotlib:

- Soil water fraction over time.
- Daily irrigation and precipitation.
- Biomass accumulation over time.
- Water stress over time.
- Daily and cumulative reward.
- Individual reward components.

Verify that the environment responds reasonably to different irrigation strategies.

## 9. Testing Requirements

Include tests for:

- Gymnasium environment compatibility using the environment checker.
- Stable-Baselines3 environment checker.
- Observation shape and data type.
- Observation values within defined bounds.
- Correct action-to-irrigation conversion.
- Correct reward calculation.
- Correct daily simulation advancement.
- Actual irrigation responding to different actions.
- No future weather leakage.
- Complete episode execution.
- Correct termination and truncation.
- Correct environment reset.
- Repeatability with identical seeds and actions.
- Separation between training, validation, and testing seasons.
- No NaN or infinite observations and rewards.

## 10. Definition of Done

Stage 1 is complete when:

- Historical AZMet weather data is successfully processed.
- AquaCrop can simulate a complete lettuce growing cycle.
- IrrigationEnv conforms to the Gymnasium API.
- Irrigation actions correctly influence simulated soil and crop conditions.
- Daily observations and rewards are calculated correctly.
- The diagnostic irrigation policies can be executed.
- Simulation logs and plots are generated.
- Environment tests pass.
- Dependencies and execution instructions are documented.

Update the README and create docs/stage-1-environment.md with the implemented design, assumptions, crop parameter sources, limitations, and instructions for running the environment.

Do not proceed to Stage 2 or implement PPO training.

## Development Instructions

Before writing code:

1. Inspect the repository and downloaded dataset.
2. Inspect the AquaCrop version and available crop configurations.
3. Verify dynamic daily irrigation integration.
4. Identify any incompatibilities in this specification.
5. Provide a concise implementation plan.

Then implement Stage 1 incrementally, run the tests, and generate validation outputs.

Keep the code straightforward and readable. Prefer conventional Python over clever abstractions.

At completion, summarize what was implemented, the files created or modified, the test results, and any unresolved limitations.

Do not claim successful execution of tests or simulations that were not actually run.