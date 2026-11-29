"""Run four diagnostic policies on one training season, without an RL agent."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(__file__).resolve().parents[1] / '.cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from src.environment import IrrigationEnv
from src.environment.weather import ROOT

POLICIES = {
    'no_irrigation': lambda obs, day: 0,
    'excessive': lambda obs, day: 20,
    'fixed_schedule': lambda obs, day: 10 if day % 3 == 0 else 0,
    'moisture_threshold': lambda obs, day: 10 if obs[0] < .7 else 0,
}


def validate(season='2021-2022', output=ROOT / 'results'):
    output = Path(output)
    for directory in ['logs', 'plots']:
        (output / directory).mkdir(parents=True, exist_ok=True)
    logs, summary = {}, []
    for name, policy in POLICIES.items():
        env = IrrigationEnv(split='train')
        obs, _ = env.reset(seed=42, options={'season': season})
        rows = []
        for day in range(env.max_episode_days):
            mm = policy(obs, day)
            obs, reward, terminated, truncated, info = env.step([2 * mm / env.max_irrigation_mm - 1])
            rows.append(info | {'terminated': terminated, 'truncated': truncated})
            if terminated or truncated:
                break
        env.close()
        frame = pd.DataFrame(rows)
        frame['cumulative_reward'] = frame.total_reward.cumsum()
        frame.to_csv(output / 'logs' / f'{season}_{name}.csv', index=False)
        logs[name] = frame
        summary.append(dict(policy=name, season=season, days=len(frame),
            irrigation_mm=frame.actual_irrigation_mm.sum(),
            biomass_t_ha=frame.biomass_t_ha.iloc[-1], drainage_mm=frame.drainage_mm.sum(),
            total_reward=frame.total_reward.sum(), termination_reason=frame.termination_reason.iloc[-1]))
    # Behavioral checks are diagnostics, not claims about agricultural optimality.
    assert logs['no_irrigation'].actual_irrigation_mm.sum() == 0
    assert logs['excessive'].actual_irrigation_mm.sum() > logs['fixed_schedule'].actual_irrigation_mm.sum()
    assert logs['excessive'].drainage_mm.sum() > logs['no_irrigation'].drainage_mm.sum()
    assert logs['excessive'].soil_water_fraction.mean() > logs['no_irrigation'].soil_water_fraction.mean()
    pd.DataFrame(summary).to_csv(output / 'logs' / f'{season}_summary.csv', index=False)
    plots = {
        'soil_water': [('soil_water_fraction', 'Available water fraction')],
        'water_inputs': [('actual_irrigation_mm', 'Irrigation (mm/day)'), ('precipitation_mm', 'Rain (mm/day)')],
        'biomass': [('biomass_t_ha', 'Dry biomass (t/ha)')],
        'stress': [('water_stress', 'Depletion stress proxy')],
        'reward': [('total_reward', 'Daily reward'), ('cumulative_reward', 'Cumulative reward')],
        'reward_components': [('growth_reward', 'Growth reward'), ('irrigation_penalty', 'Irrigation penalty'), ('stress_penalty', 'Stress penalty')],
    }
    for name, fields in plots.items():
        fig, axes = plt.subplots(len(fields), 1, figsize=(10, 3.5 * len(fields)), squeeze=False, sharex=True)
        for ax, (column, label) in zip(axes[:, 0], fields):
            for policy, frame in logs.items():
                ax.plot(frame.day, frame[column], label=policy.replace('_', ' '), alpha=.8)
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[0, 0].legend(ncol=2)
        axes[-1, 0].set_xlabel('Days after planting')
        fig.suptitle(f'Lettuce approximation — training season {season}')
        fig.tight_layout()
        fig.savefig(output / 'plots' / f'{season}_{name}.png', dpi=140)
        plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season', default='2021-2022', help='Must be a complete training season')
    parser.add_argument('--output', default=ROOT / 'results')
    args = parser.parse_args()
    validate(args.season, args.output)
