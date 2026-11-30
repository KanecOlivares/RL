"""Generate Stage 2 training and fixed-checkpoint rollout plots from CSV."""
import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

cache = Path(__file__).resolve().parents[1] / '.cache'
os.environ.setdefault('MPLCONFIGDIR', str(cache / 'matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(cache))
os.environ.setdefault('MPLBACKEND', 'Agg')

import pandas as pd
import matplotlib.pyplot as plt


def plot_series(frame, x, xlabel, panels, title, path):
    fig, axes = plt.subplots(len(panels), figsize=(9, 2.5 * len(panels)), sharex=True, squeeze=False)
    for ax, (ylabel, series) in zip(axes[:, 0], panels, strict=True):
        for column, label in series:
            ax.plot(frame[x], frame[column], marker='.' if len(frame) < 50 else None, label=label)
        if len(series) > 1:
            ax.legend()
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    axes[-1, 0].set_xlabel(xlabel)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_training(run):
    run = Path(run)
    plot_dir = run / 'plots'
    plot_dir.mkdir(exist_ok=True)
    episode_path = run / 'logs/episode_metrics.csv'
    if episode_path.exists():
        episodes = pd.read_csv(episode_path)
        if not episodes.empty:
            plot_series(episodes, 'end_timestep', 'Training timestep', [
                ('Episode return', [('total_reward', 'Return')]),
                ('Irrigation (mm)', [('total_irrigation_mm', 'Irrigation')]),
                ('Final biomass (t/ha)', [('final_biomass_t_ha', 'Biomass')]),
                ('Reward units', [('total_growth_reward', 'Growth'),
                                  ('total_irrigation_penalty', 'Irrigation penalty'),
                                  ('total_stress_penalty', 'Stress penalty')]),
                ('Saturation fraction', [('lower_saturation_fraction', 'Lower bound'),
                                         ('upper_saturation_fraction', 'Upper bound')]),
            ], 'Training episodes with sampled actions', plot_dir / 'training_episodes.png')

    metrics = pd.read_csv(run / 'logs/ppo_metrics.csv')
    plot_series(metrics, 'time/total_timesteps', 'Training timestep', [
        ('Policy gradient loss', [('train/policy_gradient_loss', 'Policy gradient loss')]),
        ('Value loss', [('train/value_loss', 'Value loss')]),
    ], 'PPO optimization during training', plot_dir / 'ppo_losses.png')


def plot_rollout(rollout, mode):
    rollout = Path(rollout)
    days = pd.read_csv(rollout / 'daily_trajectories.csv')
    days['cumulative_reward'] = days.total_reward.cumsum()
    plot_series(days, 'day', 'Simulation day', [
        ('Water (mm/day)', [('actual_irrigation_mm', 'Irrigation'), ('precipitation_mm', 'Precipitation')]),
        ('Soil water fraction', [('soil_water_fraction', 'Soil water fraction')]),
        ('Biomass (t/ha)', [('biomass_t_ha', 'Biomass')]),
        ('Daily reward', [('total_reward', 'Daily reward')]),
        ('Cumulative reward', [('cumulative_reward', 'Cumulative reward')]),
    ], f'{mode.capitalize()} fixed-checkpoint rollout · {days.season.iloc[0]}', rollout / 'rollout.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--rollout', choices=['deterministic', 'stochastic'],
                        help='Interpret the path as an evaluation rollout directory')
    args = parser.parse_args()
    if args.rollout:
        plot_rollout(args.run, args.rollout)
    else:
        plot_training(args.run)
