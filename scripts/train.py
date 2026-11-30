"""Train or resume a configured PPO irrigation agent."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plot_training import plot_training

import pandas as pd
from stable_baselines3.common.logger import configure
import yaml

from src.agents.callbacks import TrainingCallback
from src.agents.metrics import csv_writer, DAILY_FIELDS, EPISODE_FIELDS
from src.agents.ppo import DEFAULT_CONFIG, load_config, make_model, new_directory, save_checkpoint
from src.environment import IrrigationEnv
from src.environment.weather import ROOT


def git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train(config_path=DEFAULT_CONFIG, *, timesteps=None, seed=None, resume=None,
          output=ROOT / 'results/experiments', plot=True, parent_experiment_id=None):
    if parent_experiment_id is not None and resume is None:
        raise ValueError('A parent experiment requires a source checkpoint')
    started_at = datetime.now(timezone.utc)
    config = load_config(config_path, timesteps=timesteps, seed=seed)
    experiment, training, logging = (config[key] for key in ('experiment', 'training', 'logging'))
    run = new_directory(output, experiment['name'])
    checkpoints, logs = run / 'checkpoints', run / 'logs'
    checkpoints.mkdir()
    logs.mkdir()
    tensorboard_dir = str(logs / 'tensorboard') if logging['tensorboard'] else None

    with ExitStack() as stack:
        env = IrrigationEnv(split=config['environment']['split'], reward_config=config.get('reward'))
        stack.callback(env.close)
        # SB3 seeds Python, NumPy, PyTorch, and schedules the vector env reset seed.
        model = make_model(config, env, tensorboard_dir, resume)
        if resume is not None and getattr(model, 'experiment_reward_config', env.reward_config) != env.reward_config:
            raise ValueError('Resume requires the training reward configuration of the checkpoint')
        model.experiment_reward_config = env.reward_config
        start_step = model.num_timesteps
        model.experiment_evaluation_trajectories = logging['evaluation_trajectories']
        initial_path = save_checkpoint(model, checkpoints)

        config['agent'] = model.experiment_agent_config
        config['experiment']['device'] = str(model.device)
        (run / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))

        formats = ['csv']
        if logging['tensorboard']:
            formats.append('tensorboard')
        logger = configure(tensorboard_dir or str(logs), formats)
        stack.callback(logger.close)
        model.set_logger(logger)

        writers = {}
        for key, fields in (('daily_trajectories', DAILY_FIELDS), ('episode_metrics', EPISODE_FIELDS)):
            if logging[key]:
                file = stack.enter_context((logs / f'{key}.csv').open('w', newline=''))
                writers[key] = csv_writer(file, fields)
        callback = TrainingCallback(experiment['seed'], checkpoints, training['checkpoint_freq'],
                                    writers.get('daily_trajectories'), writers.get('episode_metrics'))
        start_training = perf_counter()
        try:
            model.learn(total_timesteps=training['total_timesteps'], reset_num_timesteps=resume is None,
                        callback=callback, log_interval=None)
            training_wall_seconds = perf_counter() - start_training
            model.save(checkpoints / 'final_model.zip')
        except BaseException as error:
            (run / 'failure.json').write_text(json.dumps({
                'exception': type(error).__name__, 'message': str(error),
                'training_wall_seconds': perf_counter() - start_training,
                'ending_timestep': model.num_timesteps, 'optimization_cycles_logged': callback.completed_cycles,
                'completed_episodes': callback.completed_episodes,
                'incomplete_episode': callback.incomplete_episode,
                'completed_episodes_by_season': dict(callback.completed_seasons),
            }, indent=2) + '\n')
            raise

    # SB3 puts every logger format in the same directory. Move its CSV into logs.
    (Path(tensorboard_dir or logs) / 'progress.csv').rename(logs / 'ppo_metrics.csv')
    ppo_metrics = pd.read_csv(logs / 'ppo_metrics.csv')
    dependencies = ['aquacrop', 'gymnasium', 'stable-baselines3', 'torch',
                    'numpy', 'pandas', 'matplotlib', 'PyYAML']
    if logging['tensorboard']:
        dependencies.append('tensorboard')
    weather_path = ROOT / 'data/processed/weather.csv'
    manifest = {
        'experiment_name': experiment['name'], 'run_id': run.name, 'seed': experiment['seed'],
        'requested_timesteps': training['total_timesteps'], 'actual_timesteps': model.num_timesteps - start_step,
        'starting_timestep': start_step, 'ending_timestep': model.num_timesteps,
        'optimization_cycles': callback.completed_cycles,
        'cumulative_optimization_epochs': int(ppo_metrics['train/n_updates'].iloc[-1]),
        'completed_episodes': callback.completed_episodes, 'incomplete_episode': callback.incomplete_episode,
        'completed_episodes_by_season': dict(callback.completed_seasons),
        'sampled_episodes_by_season': dict(callback.completed_seasons + Counter(
            [callback.incomplete_episode['season']] if callback.incomplete_episode else [])),
        'training_wall_seconds': training_wall_seconds, 'failures': [],
        'resumed_from': str(Path(resume).resolve()) if resume is not None else None,
        'parent_experiment_id': parent_experiment_id,
        'starting_checkpoint': str(initial_path.relative_to(run)),
        'effective_ppo': config['agent'], 'effective_device': str(model.device),
        'environment': config['environment'] | {
            'max_irrigation_mm': env.max_irrigation_mm, 'max_episode_days': env.max_episode_days,
            'reward': env.reward_config, 'crop_parameters': env.crop_parameters,
            'soil': 'ClayLoam', 'initial_water_content': 'field capacity',
            'weather': str(weather_path.relative_to(ROOT)),
            'weather_sha256': sha256(weather_path.read_bytes()).hexdigest(),
        },
        'training_seasons': list(env.seasons),
        'control_file_sha256': {
            str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / 'src/environment').glob('*.py'))
            + [ROOT / name for name in ('configs/environment.yaml', 'configs/crop.yaml',
                                       'configs/crop-resolved.json')]
        },
        'dependencies': {name: version(name) for name in dependencies},
        'python': platform.python_version(), 'git_commit': git_commit(),
        'started_at_utc': started_at.isoformat(),
    }
    manifest['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
    (run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if plot:
        plot_training(run)
    return run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--timesteps', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/experiments')
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    print(train(args.config, timesteps=args.timesteps, seed=args.seed, resume=args.resume,
                output=args.output, plot=not args.skip_plots))
