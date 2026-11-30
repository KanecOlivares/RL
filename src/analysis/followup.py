"""Shared protocol, archive inputs, and verification for the PPO follow-up."""
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file
import torch

from src.agents.metrics import OBSERVATIONS
from src.agents.ppo import load_config
from src.analysis.checkpoints import discover_checkpoints, load_evaluation_panel, read_json, write_json
from src.analysis.controlled import SEASONS, STEPS, repo_path, verify_run
from src.analysis.controlled_comparison import replay_policy_actions, suite_inputs
from src.analysis.controlled_metrics import scored_episodes
from src.analysis.convergence import (
    LIMITS, convergence_summary, convergence_windows, policy_difference, reference_panel, trajectory_difference,
)
from src.analysis.integrity import audit, policy_fingerprint
from src.analysis.learning import with_efficiency
from src.analysis.sensitivity import BEFORE, irrigation_depth, sensitivity
from src.environment.weather import ROOT

CONFIGURATIONS = ('Control', 'E2B', 'E1B', 'E1C')
TRAINING_SEEDS = (42, 123, 456)
BUDGET = STEPS[-1]
EXTENDED = tuple(step + BUDGET for step in STEPS[1:])
ANCHORS = (BUDGET, 153_600, 204_800)
ARCHIVE = ROOT / 'results/suites/stage_3_4_20261130T023829Z_kqzb9huc'
SENSITIVITY_ARCHIVE = ROOT / 'results/comparisons/stage_3_4_20261130T024529Z_vjc9g_jf'
RESTART_NOTE = ('Checkpoint resumption preserves PPO parameters and optimizer state. Simulator episodes, '
                'rollout buffers and random streams restart. The continuation may follow a different '
                'trajectory from uninterrupted 204,800-step training.')
SCORE_KEYS = ['checkpoint_timestep', 'season', 'evaluation_seed']


def original_inputs(archive):
    _, runs, missing = suite_inputs(archive)
    if set(CONFIGURATIONS) - runs.keys():
        raise ValueError(f'Missing selected archived runs: {missing}')
    selected = {key: runs[key] for key in CONFIGURATIONS}
    for key, (run, _) in selected.items():
        verify_run(run, runs['Control'][0], key)
    return selected


def checkpoint_state(path):
    data, weights, _ = load_from_zip_file(path, device='cpu')
    return data, weights


def equal_state(left, right):
    """Compare nested serialized optimizer dictionaries, including Adam moments."""
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_state(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(equal_state(a, b) for a, b in zip(left, right))
    return left == right


def verify_followup(run, parent, seed, *, continuation):
    manifest = read_json(run / 'manifest.json')
    original = read_json(parent / 'manifest.json')
    config = load_config(run / 'config.yaml')
    expected = load_config(parent / 'config.yaml', seed=seed)
    config['experiment']['name'] = expected['experiment']['name']
    start = BUDGET if continuation else 0
    steps = (BUDGET, *EXTENDED) if continuation else STEPS
    inventory = discover_checkpoints(run)
    checks = {
        'effective_config': config == expected,
        'archived_environment_and_dependencies': all(manifest[key] == original[key] for key in
            ['environment', 'control_file_sha256', 'dependencies', 'effective_ppo']),
        'training_identity': manifest['run_id'] == run.name and manifest['seed'] == seed and
            manifest['effective_device'] == 'cpu' and tuple(manifest['training_seasons']) == SEASONS,
        'budget': manifest['starting_timestep'] == start and manifest['ending_timestep'] == start + BUDGET and
            manifest['actual_timesteps'] == manifest['requested_timesteps'] == BUDGET and
            manifest['optimization_cycles'] == 100 and
            manifest['cumulative_optimization_epochs'] == (2000 if continuation else 1000) and
            tuple(inventory) == steps,
    }
    if not all(checks.values()):
        raise ValueError(f'Run protocol failed: {checks}')
    data, weights = checkpoint_state(inventory[start])
    fingerprint = policy_fingerprint(weights['policy'])
    source = discover_checkpoints(parent)[BUDGET] if continuation else None
    if continuation:
        source_data, source_weights = checkpoint_state(source)
        checks.update(parent_checkpoint=(
            manifest['parent_experiment_id'] == original['run_id'] and
            Path(manifest['resumed_from']) == source.resolve() and
            manifest['starting_checkpoint'] == str(inventory[start].relative_to(run))),
            continued_policy_matches_parent=equal_state(weights['policy'], source_weights['policy']),
            continued_optimizer_matches_parent=equal_state(weights['policy.optimizer'],
                                                           source_weights['policy.optimizer']),
            continued_counters_match_parent=all(data[key] == source_data[key] for key in
                                                ('num_timesteps', '_n_updates')))
    else:
        checks['independent_initial_state'] = (manifest['resumed_from'] is None and
            manifest['parent_experiment_id'] is None and data['num_timesteps'] == data['_n_updates'] == 0 and
            not weights['policy.optimizer']['state'])
    if not all(checks.values()):
        raise ValueError(f'Run provenance failed: {checks}')
    return manifest, checks, fingerprint


def evaluated_inputs(run, batch, reference, *, steps=STEPS, seeds=None, mode='deterministic'):
    manifest = read_json(run / 'manifest.json')
    _, episodes, daily = load_evaluation_panel(run, batch, steps=steps, seeds=seeds, mode=mode)
    scores, _ = scored_episodes(episodes, daily, SCORE_KEYS, manifest['environment'], reference)
    return with_efficiency(scores), daily


def audit_followup(run, batch, parent, seed, *, continuation):
    manifest, checks, fingerprint = verify_followup(run, parent, seed, continuation=continuation)
    steps = EXTENDED if continuation else STEPS
    _, episodes, daily = load_evaluation_panel(run, batch, steps=steps)
    logs = run / 'logs'
    report = audit(run, manifest, *(pd.read_csv(logs / name) for name in
                   ['daily_trajectories.csv', 'episode_metrics.csv', 'ppo_metrics.csv']), daily, episodes,
                   unique_policies=True)
    checks.update(report['checks'])
    checks['deterministic_actions_match_checkpoint'] = replay_policy_actions(
        discover_checkpoints(run), daily, deterministic=True)
    # Audit every checkpoint's effective settings and require valid native rewards via the raw audit.
    report.update(passed=all(checks.values()), checks=checks, initial_policy_sha256=fingerprint,
                  discrepancies=[key for key, passed in checks.items() if not passed])
    return report


def predict_panel(run, checkpoints, panel, maximum):
    frames = []
    inputs = panel[BEFORE].to_numpy(dtype=np.float32)
    for step, path in checkpoints.items():
        model = PPO.load(path, device='cpu')
        if model.num_timesteps != step or not all(model.observation_space.contains(obs) for obs in inputs):
            raise ValueError(f'Invalid checkpoint timestep or shared observation in {path}')
        actions = model.predict(inputs, deterministic=True)[0].ravel()
        frames.append(panel.assign(run_id=run.name, checkpoint_timestep=step, predicted_action=actions,
                                   predicted_irrigation_mm=irrigation_depth(actions, maximum)))
    return pd.concat(frames, ignore_index=True)


def checkpoint_comparisons(episodes, daily, predictions, *, boundary=None):
    policy, trajectories = [], []
    steps = sorted(episodes.checkpoint_timestep.unique())
    for start, end in zip(steps, steps[1:]):
        identity = dict(previous_timestep=int(start), checkpoint_timestep=int(end),
                        crosses_resumption=boundary is not None and start <= boundary < end)
        policy.extend(identity | row for row in policy_difference(
            predictions[predictions.checkpoint_timestep.eq(start)],
            predictions[predictions.checkpoint_timestep.eq(end)]))
        trajectories.extend(identity | row for row in trajectory_difference(
            daily[daily.checkpoint_timestep.eq(start)], daily[daily.checkpoint_timestep.eq(end)]))
    policy, trajectories = pd.DataFrame(policy), pd.DataFrame(trajectories)
    policy_seasons = policy[policy.stratum.isin(['all', 'reference_season'])].rename(columns={'level': 'season'})
    windows = convergence_windows(episodes, policy_seasons, trajectories, boundary=boundary)
    return dict(policy_change_metrics=policy, trajectory_change_metrics=trajectories,
                convergence_windows=windows, convergence_summary=convergence_summary(windows))


def load_sensitivity_archive(archive):
    references = pd.read_csv(archive / 'sensitivity_references.csv')
    curves = pd.read_csv(archive / 'policy_sensitivity.csv')
    curves['normalized_input'] = curves['normalized_input'].astype(np.float32)
    first = curves[curves.experiment_id.eq('Control') & curves.checkpoint_timestep.eq(0) &
                   curves.reference_id.eq(references.reference_id.iloc[0])]
    grids = {feature: group.normalized_input.to_numpy(np.float32) for feature, group in first.groupby('observation')}
    if grids.keys() != set(OBSERVATIONS) or any(len(values) != 50 for values in grids.values()):
        raise ValueError('Expected the six archived shared sensitivity grids')
    return references, curves, grids


def complete_archived_sensitivity(runs, output, archive):
    references, archived, grids = load_sensitivity_archive(archive)
    rows = []
    for key, (run, _) in runs.items():
        manifest = read_json(run / 'manifest.json')
        existing = archived[archived.experiment_id.eq(key) & archived.run_id.eq(run.name)]
        expected_rows = len(references) * len(OBSERVATIONS) * 50
        complete = {step for step, count in existing.groupby('checkpoint_timestep').size().items()
                    if count == expected_rows}
        rows.append(existing[existing.checkpoint_timestep.isin(complete)])
        missing = {step: path for step, path in discover_checkpoints(run).items() if step not in complete}
        if missing:
            _, curves, _ = sensitivity(missing, None, None, manifest, references=references, grids=grids)
            rows.append(curves.assign(experiment_id=key))
    pd.concat(rows, ignore_index=True).to_csv(output / 'policy_sensitivity.csv', index=False)


def prepare_archive(runs, output):
    reference = read_json(runs['Control'][0] / 'manifest.json')['environment']
    loaded = {key: evaluated_inputs(run, batch, reference) for key, (run, batch) in runs.items()}
    panel = reference_panel(loaded['Control'][1], reference['crop_parameters']['MaturityCD'])
    path = output / 'reference_observations.csv'
    panel.to_csv(path, index=False)
    # All consumers use the serialized vectors, including the original-checkpoint analysis.
    panel = pd.read_csv(path)
    results = {}
    for key, (run, _) in runs.items():
        episodes, daily = loaded[key]
        predictions = predict_panel(run, discover_checkpoints(run), panel, reference['max_irrigation_mm'])
        results[key] = checkpoint_comparisons(episodes, daily, predictions) | {
            'checkpoint_policy_predictions': predictions, 'checkpoint_evaluation': episodes,
        }
    for name in results['Control']:
        pd.concat([result[name].assign(experiment_id=key) for key, result in results.items()],
                  ignore_index=True).to_csv(output / f'{name}.csv', index=False)
    write_json(output / 'manifest.json', {'reference_observations': repo_path(path),
        'source_runs': {key: [repo_path(run), repo_path(batch)] for key, (run, batch) in runs.items()},
        'tolerances': LIMITS, 'training_seasons': SEASONS, 'checkpoints': STEPS})
    return path
