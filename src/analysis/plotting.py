"""Generate research figures from recorded and derived tables."""
from itertools import cycle

from scripts.plot_training import plot_series

import matplotlib.pyplot as plt
import numpy as np

from src.analysis.behavior import ACTION_DISTRIBUTIONS, FEATURES

LABELS = {
    'total_reward': 'Episode return',
    'total_irrigation_mm': 'Irrigation (mm)',
    'total_drainage_mm': 'Drainage (mm)',
    'final_biomass_t_ha': 'Final biomass (t/ha)',
    'water_stress_days': 'Water-stress days',
    'mean_soil_water_fraction': 'Mean available soil water (fraction)',
    'episode_days': 'Episode duration (days)',
    'biomass_per_irrigation': 'Biomass per irrigation (t/ha/mm)',
    'total_growth_reward': 'Growth reward',
    'total_irrigation_penalty': 'Irrigation penalty',
    'total_stress_penalty': 'Stress penalty',
    'lower_saturation_fraction': 'Lower saturation',
    'upper_saturation_fraction': 'Upper saturation',
    'raw_action': 'Raw sampled action (normalized)',
    'executed_action': 'Executed action (normalized)',
    'requested_irrigation_mm': 'Requested irrigation (mm/day)',
    'actual_irrigation_mm': 'Applied irrigation (mm/day)',
}


def save(fig, path, title):
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def learning_plots(episodes, ppo, directory, name, window):
    path = directory / 'learning'
    path.mkdir(parents=True, exist_ok=True)
    x = episodes.end_timestep
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(x, episodes.total_reward, alpha=.24, s=9, label='Completed episode')
    ax.plot(x, episodes.rolling_mean, color='tab:orange', label=f'{window}-episode mean')
    ax.fill_between(x, episodes.rolling_mean - episodes.rolling_std,
                    episodes.rolling_mean + episodes.rolling_std, color='tab:orange', alpha=.25,
                    label='±1 rolling sample SD')
    ax.set(xlabel='Training timestep', ylabel='Episode return')
    ax.legend()
    save(fig, path / 'episode_return.png', name)
    metrics = [('Episode irrigation (mm)', [('total_irrigation_mm', 'Irrigation')]),
               ('Final biomass (t/ha)', [('final_biomass_t_ha', 'Biomass')]),
               ('Water-stress days', [('water_stress_days', 'Stress')]),
               ('Drainage (mm)', [('total_drainage_mm', 'Drainage')]),
               ('Mean available soil water', [('mean_soil_water_fraction', 'Soil water')]),
               ('Duration (days)', [('episode_days', 'Duration')]),
               ('Biomass (t/ha/mm)', [('biomass_per_irrigation', 'Efficiency')])]
    plot_series(episodes, 'end_timestep', 'Training timestep', metrics,
                f'{name} · Training outcomes', path / 'physical_outcomes.png')
    plot_series(episodes, 'end_timestep', 'Training timestep', [
        ('Reward units', [(metric, LABELS[metric]) for metric in
         ('total_growth_reward', 'total_irrigation_penalty', 'total_stress_penalty')]),
        ('Saturation fraction', [(metric, LABELS[metric]) for metric in
         ('lower_saturation_fraction', 'upper_saturation_fraction')]),
    ], f'{name} · Training reward and action', path / 'rewards_and_saturation.png')
    groups = {
        'losses': [('Policy gradient loss', 'train/policy_gradient_loss'), ('Value loss', 'train/value_loss'),
                   ('Explained variance', 'train/explained_variance')],
        'policy_updates': [('Approximate KL', 'train/approx_kl'), ('Clip fraction', 'train/clip_fraction'),
                           ('Entropy loss', 'train/entropy_loss'), ('Action distribution SD', 'train/std')],
        'execution': [('Learning rate', 'train/learning_rate'), ('PPO cycles', 'time/iterations'),
                      ('Elapsed seconds', 'time/time_elapsed'), ('Steps per second', 'time/fps')],
    }
    for filename, panels in groups.items():
        plot_series(ppo, 'time/total_timesteps', 'Training timestep',
                    [(label, [(key, label)]) for label, key in panels], name, path / f'{filename}.png')
    metric_panels(episodes, ['total_reward', 'total_irrigation_mm', 'final_biomass_t_ha',
                             'water_stress_days'], 'end_timestep', 'season',
                  path / 'outcomes_by_season.png', name, 'Training timestep', scatter=True)


def metric_panels(frame, metrics, x, group, path, title, xlabel, scatter=False):
    fig, axes = plt.subplots((len(metrics) + 1) // 2, 2, figsize=(11, 3 * ((len(metrics) + 1) // 2)),
                            sharex=True, squeeze=False, layout='constrained')
    for ax, metric in zip(axes.flat, metrics):
        for label, part in frame.groupby(group, observed=True):
            if scatter:
                ax.scatter(part[x], part[metric], label=label, s=8, alpha=.45)
            else:
                ax.plot(part[x], part[metric], 'o-', label=label, markersize=3)
        ax.set(ylabel=LABELS[metric], xlabel=xlabel)
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluation_plots(episodes, aggregate, diagnostic, directory, name):
    path = directory / 'evaluation'
    path.mkdir(parents=True, exist_ok=True)
    metric_panels(episodes, ['total_reward', 'total_irrigation_mm', 'final_biomass_t_ha',
                             'water_stress_days', 'total_drainage_mm'],
                  'checkpoint_timestep', 'season', path / 'outcomes_by_season.png',
                  f'{name} · Fixed deterministic policies', 'Checkpoint timestep')
    metric_panels(episodes, ['total_growth_reward', 'total_irrigation_penalty', 'total_stress_penalty'],
                  'checkpoint_timestep', 'season', path / 'rewards_by_season.png',
                  f'{name} · Fixed deterministic policies', 'Checkpoint timestep')
    fig, ax = plt.subplots(figsize=(9, 4))
    returns = aggregate[aggregate.metric == 'total_reward']
    ax.errorbar(returns.checkpoint_timestep, returns['mean'], yerr=returns['std'].fillna(0),
                fmt='o-', capsize=3, label='Mean ±1 SD across weather seasons')
    if not diagnostic.empty:
        styles = zip(('tab:red', 'tab:green', 'tab:orange', 'tab:purple'), ('--', '-.', ':', '--'))
        for (policy, group), (color, linestyle) in zip(diagnostic.groupby('policy'), styles, strict=True):
            ax.axhline(group.total_reward.mean(), color=color, linestyle=linestyle,
                       linewidth=1, label=policy.replace('_', ' '))
    ax.set(xlabel='Checkpoint timestep', ylabel='Episode return')
    ax.legend(fontsize=8, ncol=2)
    save(fig, path / 'aggregate_return.png', name)
    fig, ax = plt.subplots(figsize=(9, 5))
    for season, group in episodes.groupby('season'):
        line, = ax.plot(group.total_irrigation_mm, group.final_biomass_t_ha, 'o-', label=season, markersize=4)
        start, end = group.iloc[0], group.iloc[-1]
        ax.scatter(start.total_irrigation_mm, start.final_biomass_t_ha, marker='o', facecolors='white',
                   edgecolors=line.get_color(), s=55, zorder=3)
        ax.scatter(end.total_irrigation_mm, end.final_biomass_t_ha, marker='*',
                   color=line.get_color(), s=85, zorder=3)
    markers = cycle(['s', 'v', '^', 'D'])
    for policy, group in diagnostic.groupby('policy') if not diagnostic.empty else []:
        ax.scatter(group.total_irrigation_mm, group.final_biomass_t_ha,
                   marker=next(markers), label=policy.replace('_', ' '))
    ax.set(xlabel='Irrigation (mm)', ylabel='Final biomass (t/ha)')
    ax.legend(fontsize=8)
    save(fig, path / 'biomass_irrigation.png', f'{name}\nOpen circle: initial policy · Star: final policy')


def action_plot(histograms, source, steps, path, name):
    subset = histograms[histograms.source.eq(source) & histograms.season.isna()]
    group = 'period' if source == 'training' else 'checkpoint_timestep'
    subset = subset[subset[group].notna()]
    if source == 'evaluation':
        subset = subset[subset[group].isin(steps)]
    metrics = [metric for metric in ACTION_DISTRIBUTIONS if metric in set(subset.metric)]
    fig, axes = plt.subplots(len(metrics), figsize=(10, 2.7 * len(metrics)), squeeze=False)
    for ax, metric in zip(axes[:, 0], metrics, strict=True):
        for value, series in subset[subset.metric == metric].groupby(group, observed=True):
            ax.stairs(series.fraction, np.r_[series.bin_left, series.bin_right.iloc[-1]], label=f'{int(value):,}')
        ax.set(xlabel=LABELS[metric], ylabel='Fraction per bin')
    axes[0, 0].legend(ncol=3, fontsize=8, title=group.replace('_', ' '))
    save(fig, path, f'{name} · {source.capitalize()} action distributions')


def observation_plot(train, evaluation, bins, matrix, path, name):
    last = evaluation.checkpoint_timestep.max()
    final = evaluation[evaluation.checkpoint_timestep == last]
    for label, frame in [('training', train), ('evaluation', final)]:
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
        pooled = bins[bins.source.eq(label) & bins.season.isna()]
        pooled = pooled[pooled.period.isna()] if label == 'training' else pooled[pooled.checkpoint_timestep.eq(last)]
        for ax, (feature, (axis, _)) in zip(axes.flat, FEATURES.items(), strict=True):
            field = feature + '_input'
            # A density plot keeps all recorded days and avoids overplotting.
            ax.hexbin(frame[field], frame.actual_irrigation_mm, gridsize=35, mincnt=1, bins='log', cmap='Blues')
            line = pooled[pooled.observation == field]
            ax.errorbar((line.bin_left + line.bin_right) / 2, line.mean_irrigation_mm,
                        yerr=line.std_irrigation_mm.fillna(0), fmt='o-', color='tab:orange',
                        markersize=3, linewidth=1, label='Bin mean ±1 daily SD')
            ax.set(xlabel=axis, ylabel='Applied irrigation (mm/day)')
        axes[0, 0].legend(fontsize=7)
        title = f'{name} · All training days' if label == 'training' else f'{name} · Final checkpoint ({last:,})'
        save(fig, path / f'observation_action_{label}.png', title)
        rows = matrix[matrix.source.eq(label) & matrix.season.isna()]
        rows = rows[rows.period.isna()] if label == 'training' else rows[rows.checkpoint_timestep.eq(last)]
        fields = [feature + '_input' for feature in FEATURES] + ['executed_action']
        labels = ['Soil water', 'Elapsed days', 'Canopy', 'Prev. temp.', 'Prev. rain', 'Prev. ET', 'Action']
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
        for ax, method in zip(axes, ['pearson', 'spearman'], strict=True):
            values = np.full((len(fields), len(fields)), np.nan)
            for _, row in rows.iterrows():
                i, j = fields.index(row.x), fields.index(row.y)
                values[i, j] = values[j, i] = row[method]
            image = ax.imshow(values, vmin=-1, vmax=1, cmap='RdBu_r')
            for i, j in zip(*np.where(np.isfinite(values))):
                ax.text(j, i, f'{values[i, j]:.2f}', ha='center', va='center', fontsize=7)
            ax.set_title(method.capitalize())
            ax.set_xticks(range(len(fields)), labels, rotation=45, ha='right')
            ax.set_yticks(range(len(fields)), labels)
        fig.colorbar(image, ax=axes, shrink=.75)
        fig.suptitle(title)
        fig.savefig(path / f'correlation_matrix_{label}.png', dpi=130)
        plt.close(fig)


def sensitivity_plots(data, steps, path, name):
    for season, frame in data[data.checkpoint_timestep.isin(steps)].groupby('reference_season'):
        fig, axes = plt.subplots(3, 6, figsize=(19, 9), sharey=True)
        for i, stage in enumerate(['early', 'middle', 'late']):
            for ax, (feature, (label, _)) in zip(axes[i], FEATURES.items(), strict=True):
                rows = frame[frame.stage.eq(stage) & frame.observation.eq(feature)]
                for checkpoint, part in rows.groupby('checkpoint_timestep'):
                    ax.plot(part.physical_input, part.predicted_irrigation_mm, label=f'{checkpoint:,}')
                ax.set_xlabel(label, fontsize=8)
            axes[i, 0].set_ylabel(f'{stage.capitalize()} · Irrigation (mm/day)')
        axes[0, 0].legend(fontsize=7, title='Checkpoint')
        save(fig, path / f'sensitivity_{season}.png', f'{name} · Controlled observation sensitivity · {season}')


def temporal_plots(temporal, steps, path, name):
    panels = [
        ('Irrigation (mm/day)', 'actual_irrigation_mm'), ('Cumulative irrigation (mm)', 'cumulative_irrigation_mm'),
        ('Available soil water', 'soil_water_fraction'), ('Biomass (t/ha)', 'biomass_t_ha'),
        ('Depletion stress proxy', 'water_stress'), ('Precipitation (mm/day)', 'precipitation_mm'),
        ('Reference ET (mm/day)', 'reference_et_mm'), ('Daily return', 'total_reward'),
        ('Cumulative return', 'cumulative_reward'), ('Drainage (mm/day)', 'drainage_mm'),
    ]
    for season, frame in temporal[temporal.checkpoint_timestep.isin(steps)].groupby('season'):
        fig, axes = plt.subplots(5, 2, figsize=(12, 12), sharex=True)
        for ax, (label, metric) in zip(axes.flat, panels, strict=True):
            for checkpoint, part in frame.groupby('checkpoint_timestep'):
                ax.plot(part.day, part[metric], label=f'{checkpoint:,}', linewidth=1)
            ax.set(ylabel=label)
            ax.grid(alpha=.2)
        for ax in axes[-1]:
            ax.set_xlabel('Growing day')
        axes[0, 0].legend(title='Checkpoint', ncol=2, fontsize=7)
        save(fig, path / f'temporal_{season}.png', f'{name} · {season} deterministic trajectories')


def behavior_plots(train, evaluation, temporal, tables, steps, directory, name):
    path = directory / 'behavior'
    path.mkdir(parents=True, exist_ok=True)
    for source in ('training', 'evaluation'):
        action_plot(tables['action_histograms'], source, steps, path / f'actions_{source}.png', name)
    observation_plot(train, evaluation, tables['observation_action_bins'], tables['observation_correlation_matrix'],
                     path, name)
    sensitivity_plots(tables['policy_sensitivity'], steps, path, name)
    temporal_plots(temporal, steps, path, name)
