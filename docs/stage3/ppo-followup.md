# PPO convergence and reproducibility

Stages 3.4b and 3.5 follow four existing configurations. The control uses an
irrigation weight of 0.1 and gamma 0.99. E2B changes gamma to 0.999. E1B and
E1C change the irrigation weight to 0.3 and 0.5, respectively. Each run inherits
its effective PPO and environment settings from the corresponding archived
run. The eligible seasons are 2021–2022, 2022–2023, and 2023–2024.

## Execution and regeneration

Run from the repository root with the archived Python 3.12.2 dependencies.
The follow-up launcher creates twelve training runs. Use the analysis command
with the existing ledger when regenerating results.

```sh
python -m scripts.run_ppo_followup --workers 3
# Set SUITE to the directory printed by the launcher.
python -m scripts.analyze_ppo_followup --suite "$SUITE" --run-diagnostics
python -m pytest -q
```

The launcher saves the pre-continuation checkpoint analysis and frozen
reference observations under the suite's `archive_analysis/`. The executed
[suite ledger](../../results/suites/stage_3_followup_20261130T025956Z_yc0lxtx3/suite.json)
pins the checkpoints and evaluation batches used by the reports. Separate
workers use one CPU environment and one numerical thread each. The four
continuations each add 102,400 steps and 100 PPO updates to the original
seed-42 checkpoint. Only the ten new checkpoints per continuation receive
deterministic rollouts. The eight independent runs begin with fresh networks
and evaluate all eleven checkpoints. Each checkpoint receives one rollout per
training season. The ledger tracks per-run failures and output paths, with
per-run integrity audits in `audits/`.

The verifier matches the continuation's start to the source policy, Adam
moments, optimizer settings, counters, and effective configuration. Restarting
also initializes a new simulator episode, discards any old rollout buffer, and
reseeds random streams. An uninterrupted 204,800-step run can therefore
follow a different trajectory. Independent initialization is checked by
hashing the initial policy tensors across configurations and seeds.

The analysis creates two new directories under `results/comparisons/`.
Their manifests pin the source suite, observation panel, and sensitivity
archive. Each directory contains CSVs, a JSON summary, and consolidated
figures. Use `--skip-plots` for tables alone. Existing stochastic batches
are reusable on every rerun. The analysis reads the original run directories
and verifies their hashes against the pre-training snapshot. It also hashes
completed new run directories before and after analysis.

## Stability rules

Windows contain four consecutive 10,240-step checkpoints. Return, irrigation,
and biomass use the range divided by the absolute mean, with tolerances of
1%, 5%, and 1%. For an absolute mean within (10^{-9}) of zero, a range at or
below (10^{-9}) is treated as flat. A wider range with a near-zero mean leaves
the relative metric undefined and the window fails that criterion.

Policy and trajectory windows require all three adjacent mean absolute
differences to be strictly below 0.5 mm. Shared policy inputs come from
archived control rollouts spanning every training season and growth stage.
The panel retains unique observations closest to the minimum, quartiles, and
maximum of soil moisture and the extremes of recent rain, temperature, and
reference ET within each season and stage. Identifiers and the full original
vectors are in `reference_observations.csv`. Controlled one-feature
perturbations retain the original nine sensitivity references and the same
50 points per feature. Irrigation predictions use the bounded action mapping.

Trajectory comparisons pair daily applied irrigation on simulation date
within season. Their pooled statistics use all matched days and record unmatched
days in each direction. A window with an unmatched day fails the trajectory
criterion. Policy and trajectory CSVs include means, medians, 90th and 95th
percentiles, and maxima. Fixed observations isolate the difference in policy
outputs. Weather-matched trajectories also reflect the states produced by each
policy. Both mean and season-specific windows are retained.

The summary records the first pass, pass-to-fail regression boundaries, final
pass, and the start of any terminal streak with at least two passing windows.
The resumption boundary is at 102,400. Retain the full checkpoint history to
interpret persistent and intermittent changes.

## Independent-seed comparisons

Reproducibility uses the four archived seed-42 policies and the eight new
independent runs, all at 102,400 steps. A policy's seed-level outcome is the
unweighted mean of its three weather-season outcomes. The resulting
descriptive statistics use the independent seeds, with sample SD and range.
Matched comparisons first subtract within seed and season, then average the
three seasonal differences within seed. Percentage changes require a
positive reference. Irrigation efficiency is undefined at zero irrigation.
Native returns are available for within-objective analysis. The original
reward is reconstructed from logged daily outcomes for comparisons across
reward objectives.

The stochastic diagnostic selects the largest adjacent common-return loss of
at least 2 points in any training season or their mean per new run. It evaluates
the affected checkpoint and immediately available neighbors with evaluation
seeds 101, 202, 303, 404, and 505. The stored outcomes retain all five evaluation
replicates and their matched deterministic values. The results describe the
action-selection effect for those frozen policies.
