"""Checkpoint inventory and deterministic evaluation batch inputs."""
from hashlib import sha256
import json
from pathlib import Path
import re

import pandas as pd

from src.environment import IrrigationEnv
from src.environment.weather import ROOT


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def discover_checkpoints(run):
    """Use numeric labels as policy IDs and include an off-schedule final policy."""
    run = Path(run)
    numbered = {}
    for path in sorted((run / 'checkpoints').glob('*.zip')):
        match = re.fullmatch(r'model_(\d+)_steps\.zip', path.name)
        if not match:
            continue
        step = int(match[1])
        if step in numbered:
            if path.read_bytes() != numbered[step].read_bytes():
                raise ValueError(f'Conflicting checkpoints for timestep {step}')
        else:
            numbered[step] = path
    if not numbered:
        raise ValueError(f'No numbered checkpoints in {run}')
    final = run / 'checkpoints/final_model.zip'
    if final.is_file() and (run / 'manifest.json').is_file():
        numbered.setdefault(read_json(run / 'manifest.json')['ending_timestep'], final)
    return dict(sorted(numbered.items()))


def assert_current_environment(manifest, env, *, split=None):
    settings = manifest['environment']
    weather_path = ROOT / settings['weather']
    actual = {
        'split': env.split, 'n_envs': 1, 'max_irrigation_mm': env.max_irrigation_mm,
        'max_episode_days': env.max_episode_days, 'reward': env.reward_config,
        'crop_parameters': env.crop_parameters, 'soil': 'ClayLoam',
        'initial_water_content': 'field capacity',
        'weather_sha256': sha256(weather_path.read_bytes()).hexdigest(),
    }
    if weather_path != ROOT / 'data/processed/weather.csv' or any(
        (split if key == 'split' and split is not None else settings[key]) != value
        for key, value in actual.items()
    ):
        raise ValueError('Current evaluation environment differs from the training manifest')
    for name, digest in manifest.get('control_file_sha256', {}).items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Current evaluation control differs from training: {name}')


def training_seasons(manifest, requested=None):
    env = IrrigationEnv(split='train', reward_config=manifest['environment']['reward'])
    try:
        seasons = tuple(manifest['training_seasons'])
        if not seasons or len(set(seasons)) != len(seasons) or set(seasons) != set(env.seasons):
            raise ValueError('Experiment must use exactly the complete training seasons')
        if requested is not None and set(requested) != set(seasons):
            raise ValueError('Checkpoint evaluation requires all complete training seasons only')
        assert_current_environment(manifest, env)
        return seasons
    finally:
        env.close()


def load_evaluations(run, evaluation=None):
    return load_evaluation_panel(run, evaluation)


def load_evaluation_panel(run, evaluation=None, *, steps=None, seeds=None, mode='deterministic'):
    run = Path(run)
    if evaluation is None:
        candidates = sorted((run / 'rollouts').glob('checkpoints_*/manifest.json'))
        if not candidates:
            raise ValueError('No completed checkpoint evaluation batch. Run scripts.evaluate_checkpoints.')
        evaluation = candidates[-1].parent
    evaluation = Path(evaluation)
    batch = read_json(evaluation / 'manifest.json')
    manifest = read_json(run / 'manifest.json')
    if batch['run_id'] != manifest['run_id']:
        raise ValueError('Evaluation batch belongs to a different experiment')
    expected_steps = tuple(discover_checkpoints(run)) if steps is None else tuple(steps)
    expected_seeds = (manifest['seed'],) if seeds is None else tuple(seeds)
    if (batch.get('mode', 'deterministic') != mode or
        tuple(batch.get('seeds', [batch['seed']])) != expected_seeds or
        tuple(batch.get('checkpoints', expected_steps)) != expected_steps):
        raise ValueError('Evaluation panel mode, seeds, or checkpoints differ from the requested protocol')
    episodes, daily = [], []
    for item in batch['rollouts']:
        rollout = evaluation / item['directory']
        metadata = read_json(rollout / 'manifest.json')
        step, season = item['checkpoint_timestep'], item['season']
        seed = item.get('seed', batch['seed'])
        if (metadata['checkpoint_timestep'], metadata['season'], metadata['mode'],
            metadata['split'], metadata['experiment_id'], metadata['environment'],
            metadata['seed']) != (step, season, mode, 'train', batch['run_id'],
                                  manifest['environment'], seed):
            raise ValueError(f'Inconsistent evaluation metadata in {rollout}')
        identity = dict(run_id=batch['run_id'], checkpoint_timestep=step,
                        model_id=metadata['model_id'], evaluation_seed=metadata['seed'])
        episode = pd.read_csv(rollout / 'episode_metrics.csv')
        days = pd.read_csv(rollout / 'daily_trajectories.csv')
        if (len(episode) != 1 or not episode.season.eq(season).all() or
            not days.season.eq(season).all() or not days.split.eq('train').all() or
            episode.iloc[0].seed != seed or
            episode.iloc[0].termination_reason != metadata['termination_reason'] or
            len(days) != metadata['episode_days']):
            raise ValueError(f'Inconsistent recorded rollout in {rollout}')
        episodes.append(episode.assign(**identity, rollout_directory=item['directory']))
        daily.append(days.assign(**identity))
    if not episodes:
        raise ValueError('Evaluation batch has no episodes')
    episodes = pd.concat(episodes, ignore_index=True)
    daily = pd.concat(daily, ignore_index=True)
    expected = {(step, season, seed) for step in expected_steps
                for season in manifest['training_seasons'] for seed in expected_seeds}
    actual = set(zip(episodes.checkpoint_timestep, episodes.season, episodes.evaluation_seed))
    if actual != expected or len(episodes) != len(expected):
        raise ValueError('Evaluation must contain exactly one rollout per checkpoint, training season, and seed')
    return evaluation, episodes, daily
