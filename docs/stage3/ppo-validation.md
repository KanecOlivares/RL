# Stage 3.6 validation and model selection

The validation study evaluates the control and irrigation weights 0.3 and
0.5 at the original 102,400-step budget for seeds 42, 123, and 456. It also
evaluates the four Stage 1 diagnostic policies on the complete 2024–2025
validation season. The original training and evaluation archives are read
during preflight and protected by SHA-256 hashes.

The [selection protocol](../../configs/experiments/stage_3_6_validation.yaml)
fixes deterministic evaluation seed 42, the 95% biomass floor per training
seed, and the order of tie-breaks. Candidates rank by full-precision mean
applied irrigation when all three seeds clear the threshold. Mean irrigation
values within an absolute tolerance of (10^{-9}) mm enter the tie rules.
If candidates remain exactly tied after all rules and the control is outside
that tie, the manifest records a joint rank with no selection. Native rewards
follow each training configuration. The original reward reconstructs a common
scale from the physical logs.

The first launch with `python -m scripts.run_ppo_validation` verifies each
numbered checkpoint, writes the frozen protocol and source hashes, runs the
13 episodes, and writes the selection and derived outputs. To regenerate the
analysis from this completed execution, use the existing directory.

```sh
VALIDATION=results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya
python -m scripts.run_ppo_validation --analyze "$VALIDATION"
python -m pytest -q
```

`--skip-plots` generates tables alone. Regeneration replays deterministic
actions on existing observations for audit and checks the frozen selection
for equality while preserving its original timestamp. Raw episode and
trajectory files live in `validation_rollouts/`. The analysis records
within-seed differences versus the control, matches each candidate to both
reference heuristics, and compares validation to the three archived training
seasons. Percentage changes use strictly positive reference values.

The [frozen selection manifest](../../results/comparisons/stage_3_6_validation_20261130T035626Z_7vp38dya/selected_configuration.json)
identifies all three checkpoint paths and hashes for Stage 4. The
[research report](../../reports/2026-11-29-validation-and-model-selection.md)
summarizes the observed validation outcomes and their limits.
