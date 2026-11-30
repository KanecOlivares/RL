"""Evaluate one fixed PPO checkpoint on a complete development season."""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plot_training import plot_rollout

from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from src.agents.metrics import csv_writer, daily_row, summarize_episode, DAILY_FIELDS, EPISODE_FIELDS
from src.agents.ppo import new_directory
from src.environment import IrrigationEnv
from src.environment.weather import SPLITS


def evaluate(model_path, season, *, deterministic=True, seed=None, trajectories=None, output=None,
             plot=True, experiment_id=None, environment=None):
    development_seasons = {
        f'{year}-{year + 1}': split for split in ('train', 'validation') for year in SPLITS[split]
    }
    if season not in development_seasons:
        raise ValueError('Evaluation requires a development season from train or validation')
    model_path = Path(model_path).resolve()
    model = PPO.load(model_path, device='cpu')
    model_reward = getattr(model, 'experiment_reward_config', None)
    reward = environment['reward'] if environment is not None else model_reward
    if model_reward is not None and reward != model_reward:
        raise ValueError('Evaluation reward differs from checkpoint training reward')
    env = IrrigationEnv(split=development_seasons[season], reward_config=reward)
    try:
        if season not in env.seasons:
            raise ValueError(f'Season {season!r} is unavailable or incomplete')
        if env.observation_space != model.observation_space or env.action_space != model.action_space:
            raise ValueError('Checkpoint spaces do not match IrrigationEnv')
        if seed is None:
            seed = model.seed if model.seed is not None else 42
        if trajectories is None:
            trajectories = getattr(model, 'experiment_evaluation_trajectories', True)
        set_random_seed(seed)
        obs, _ = env.reset(seed=seed, options={'season': season})
        days = []
        for _ in range(env.max_episode_days):
            action, _ = model.predict(obs, deterministic=deterministic)
            next_obs, _, terminated, truncated, info = env.step(action)
            days.append(daily_row(None, 1, obs, action, next_obs, info, terminated, truncated))
            obs = next_obs
            if terminated or truncated:
                break
        else:
            raise RuntimeError('Evaluation ended without an episode boundary')
    finally:
        env.close()

    mode = 'deterministic' if deterministic else 'stochastic'
    if output is None:
        parent = model_path.parent
        output = (parent.parent if parent.name == 'checkpoints' else parent) / 'rollouts'
    rollout = new_directory(output, f'{model_path.stem}_{season}_{mode}')
    with (rollout / 'episode_metrics.csv').open('w', newline='') as file:
        csv_writer(file, EPISODE_FIELDS).writerow(summarize_episode(days, seed))
    (rollout / 'manifest.json').write_text(json.dumps({
        'checkpoint': str(model_path), 'checkpoint_timestep': model.num_timesteps,
        'model_id': model_path.stem, 'experiment_id': experiment_id, 'environment': environment,
        'season': season, 'split': env.split, 'mode': mode, 'seed': seed,
        'episode_days': len(days), 'termination_reason': days[-1]['termination_reason'],
        'daily_trajectories': trajectories,
    }, indent=2) + '\n')
    if trajectories:
        with (rollout / 'daily_trajectories.csv').open('w', newline='') as file:
            csv_writer(file, DAILY_FIELDS).writerows(days)
        if plot:
            plot_rollout(rollout, mode)
    return rollout


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--season', required=True)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument('--deterministic', dest='deterministic', action='store_true', default=True)
    policy.add_argument('--stochastic', dest='deterministic', action='store_false')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--trajectories', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(evaluate(args.model, args.season, deterministic=args.deterministic, seed=args.seed,
                   trajectories=args.trajectories, output=args.output))
