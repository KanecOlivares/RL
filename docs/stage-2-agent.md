# Stage 2 PPO agent

The Stage 2 smoke run verifies policy updates, checkpoint serialization, and
experiment logging. Its duration only supports infrastructure checks.

## Configuration and execution

Use Python 3.12.2 and install `requirements.txt` in a virtual environment.
Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m scripts.train --config configs/ppo.yaml
python -m pytest -q
```

The training command prints the run directory. Set `RUN` to that directory for
evaluation, plotting, and TensorBoard.

```sh
python -m scripts.evaluate --model "$RUN/checkpoints/model_000000_steps.zip" --season 2021-2022 --deterministic
python -m scripts.evaluate --model "$RUN/checkpoints/final_model.zip" --season 2021-2022 --deterministic
python -m scripts.plot_training "$RUN"
tensorboard --logdir "$RUN/logs/tensorboard"
```

Use `--stochastic` to sample from the fixed policy and `--seed` to control that
sampling. Evaluation uses a fresh environment and a complete season from the
training or validation split. Use `python -m scripts.plot_training "$ROLLOUT"
--rollout deterministic` to regenerate a rollout plot, where `ROLLOUT` is the
printed rollout directory. Pass `stochastic` for a stochastic rollout.

The baseline uses Stable-Baselines3 PPO with `MlpPolicy`, a diagonal Gaussian
over one continuous action and a critic predicting discounted return. Both
have separate 64×64 Tanh networks and receive the same six observations. SB3
clips the executed action to [−1, 1]. The environment maps that scalar to
0–20 mm/day. The baseline uses CPU, seed 42, and one environment. It collects
1,024 steps per rollout, optimizes for 10 epochs in batches of 64, and requests
2,048 steps. All configured PPO settings and resolved constructor defaults are
saved in `config.yaml`. Policy internals use SB3 defaults where YAML supplies
no override.

The environment draws a complete training season at each reset. The processed
dataset provides 2021–2022, 2022–2023, and 2023–2024 for training, 2024–2025 for
validation, and 2025–2026 for final testing. Stage 2 evaluation accepts only
development seasons. There is no observation or reward normalization wrapper.

## Run files and checkpoints

The entry points live in `scripts/`, configuration in `configs/ppo.yaml`, and
model setup, callbacks, and CSV schemas in `src/agents/`. The Stage 1 simulator
implementation is in `src/environment/`.

Each run receives a unique directory. It contains `config.yaml` and
`manifest.json` with the seed, dependency versions, Git HEAD, UTC timestamps,
environment/reward settings, weather hash, season eligibility, and requested
and actual timesteps. PPO operates on complete rollouts, so requested durations
round up to a rollout boundary.

`checkpoints/` contains the starting policy, periodic policies, and
`final_model.zip`. Numbered filenames use cumulative timesteps. A checkpoint
frequency crossed within a rollout takes effect at that rollout's post-update
boundary. SB3 normally dumps its optimization metrics before the next update.
The callback instead dumps metrics and saves due checkpoints at the next
rollout start or training end, after the preceding update.

To resume a checkpoint produced by this pipeline, pass it using
`python -m scripts.train --resume "$RUN/checkpoints/final_model.zip"`. The new
run inherits the saved PPO settings and optimizer state. YAML or command-line
overrides control the new run's duration, seed, device (YAML), and logging
(YAML). `--timesteps` requests additional steps, and cumulative checkpoint
labels and log timesteps continue from the loaded counter. Season resets and
random streams restart, so resuming can diverge from uninterrupted training.
The original Python 3.12.0 environment failed inside the nested ZIP reader
during `PPO.load`. Python 3.12.2 passed checkpoint loading with the standard
SB3 implementation. Partial observability and the depletion-based stress proxy
carry over from [Stage 1](stage1/stage-1-environment.md).

## Metrics

**Learning** · `logs/ppo_metrics.csv` and `logs/tensorboard/` contain SB3 values
sampled after each optimization cycle, including the last. Episode means come
from SB3's rolling stats window. The learning rate is the optimizer step size.
Policy gradient loss is the clipped objective with the training sign convention.
Value loss is squared return-prediction error. Entropy loss is the negative
entropy term. Approximate KL estimates policy change, clip fraction is the
share of ratios outside the clipping interval, and clip range is the ratio
tolerance around 1. Explained variance scores the rollout value predictions.
`train/std` is the mean action-distribution standard deviation in normalized
action units. `train/loss` is the last minibatch's combined objective.
`train/n_updates` counts cumulative PPO epochs, and `time/iterations` counts
this run's rollout/optimization cycles. `time/total_timesteps` is cumulative
environment steps. Elapsed time is in seconds and FPS is environment steps
per second since the run started. SB3 excludes some counters from TensorBoard,
and the CSV retains them.

**Episodes** · `logs/episode_metrics.csv` has one row per completed episode.
The run-local episode ID starts at 1. Start and end timesteps are inclusive
transition indices, and duration is the number of simulated days. The row
includes the experiment seed, season, and simulator termination reason. It
sums daily rewards, their three components, applied irrigation, precipitation,
and drainage. Final biomass and mean soil water fraction describe the recorded
end-of-day states. A water-stress day has a positive depletion proxy. Action
mean, population standard deviation, minimum, and maximum use the executed
normalized action. The lower and upper saturation fractions count actions
at or below −0.95 and at or above 0.95, respectively. The manifest identifies
any incomplete final episode and its timestep range.

**Days** · `logs/daily_trajectories.csv` records one transition per simulated
day, with cumulative training timestep, episode ID, season, split, one-based
simulation day, and ISO date. Before/after observations store soil water
fraction, elapsed days divided by 120, canopy fraction, and weather features
scaled as mean °C / 40, precipitation / 20, and reference ET / 10. Before
observations use the previous day's weather. After observations use the
completed day's weather and retain the terminal state across SB3 auto-resets.
`raw_action` is the PPO sample from the callback's rollout locals. The executed
scalar is the bounded action passed to the environment. Requested/applied
irrigation, precipitation, ET, and drainage are in mm for the recorded day.
Biomass and its daily change are in t/ha. Soil water, canopy and the stress
proxy are dimensionless fractions. Daily reward equals growth reward minus
the two positive penalty terms, in reward units. Terminated and truncated flags
indicate the type of boundary and the reason column is populated at completion.

**Evaluation** · `rollouts/` contains a separate directory per invocation
with a checkpoint/season/seed manifest and an episode summary. By default it
also contains the daily CSV and a plot of irrigation, precipitation, soil
water, biomass, and daily and cumulative reward. Evaluation CSVs share the
training schema and leave training timesteps and raw action blank. The
`logging` flags in YAML control optional outputs. Training plots in `plots/`
use optimization and completed-episode logs from the evolving policy.

## Smoke run result

The seed-42 CPU run completed 2,048 steps, 20 episodes, and two optimization
cycles. The final episode stopped at day 48 when the training budget ended.
The checkpoints at 1,024 and 2,048 timesteps contained 160 and 320 Adam steps.
All 9,347 trainable scalars changed between the starting and final policies.
The initial and final checkpoints each completed a 100-day deterministic
rollout on 2021–2022. The run directory contains the CSVs, TensorBoard event file,
checkpoints, and four figures. The test suite passed all 26 tests with the two
existing Gymnasium warnings about observation-space bounds.
[Experiment manifest](../results/experiments/ppo_baseline_20261129T213445Z_cq46iv0e/manifest.json)
