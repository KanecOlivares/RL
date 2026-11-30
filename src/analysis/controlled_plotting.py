"""Consolidated plots for the archived Stage 3.4 comparison tables."""
from src.analysis.plotting import save

import matplotlib.pyplot as plt
import numpy as np

from src.analysis.controlled import EXPERIMENT_IDS, SEASONS

COLORS = dict(zip(EXPERIMENT_IDS, ['#3d4853', '#007c78', '#339a79', '#86b84e',
                                  '#265dc0', '#529dd8', '#af622c', '#a84b79'], strict=True))
LABELS = {
    'common_reference_return': 'Common-reference return',
    'total_reward': 'Native return',
    'total_irrigation_mm': 'Irrigation (mm)',
    'final_biomass_t_ha': 'Final biomass (t/ha)',
    'water_stress_days': 'Water-stress days',
    'total_drainage_mm': 'Drainage (mm)',
    'train/std': 'Policy action SD',
    'entropy': 'Policy entropy',
    'train/explained_variance': 'Explained variance',
    'train/value_loss': 'Value loss',
}
GROUPS = {
    'reward': ['Control', 'E1A', 'E1B', 'E1C'],
    'discount': ['Control', 'E2A', 'E2B'],
    'entropy': ['Control', 'E3A', 'E3B'],
}
HEURISTICS = {
    'moisture_threshold': ('Threshold', '^'), 'fixed_schedule': ('Fixed schedule', 's'),
    'no_irrigation': ('No irrigation', 'v'), 'excessive': ('Excessive irrigation', 'X'),
}


def checkpoint_lines(ax, aggregates, configs, metric):
    for name in configs:
        rows = aggregates[aggregates.experiment_id.eq(name) & aggregates.metric.eq(metric)]
        ax.plot(rows.checkpoint_timestep, rows['mean'], 'o-', markersize=3, color=COLORS[name], label=name)
    ax.set(xlabel='Checkpoint timestep', ylabel=LABELS[metric])
    ax.grid(alpha=.16)


def ppo_lines(ax, ppo, configs, metric):
    for name in configs:
        rows = ppo[ppo.experiment_id.eq(name)]
        ax.plot(rows['time/total_timesteps'], rows[metric], color=COLORS[name], label=name)
    ax.set(xlabel='Training timestep', ylabel=LABELS[metric])
    ax.grid(alpha=.16)


def tradeoff(ax, data, configs, heuristics):
    for name in configs:
        row = data[data.experiment_id.eq(name)].iloc[0]
        ax.scatter(row.total_irrigation_mm, row.final_biomass_t_ha, color=COLORS[name],
                   label=name, s=50, marker='o', edgecolor='white', linewidth=.6, zorder=3)
    for name in heuristics:
        row = data[data.experiment_id.eq(name)].iloc[0]
        label, marker = HEURISTICS[name]
        ax.scatter(row.total_irrigation_mm, row.final_biomass_t_ha, color='black',
                   marker=marker, label=label, s=45, zorder=2)
    ax.set(xlabel=LABELS['total_irrigation_mm'], ylabel=LABELS['final_biomass_t_ha'])
    ax.grid(alpha=.16)


def plot_reward(tables, directory):
    configs = GROUPS['reward']
    tradeoffs = tables['reward_tradeoffs']
    pooled = tradeoffs[tradeoffs.season.eq('mean')]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, metric in zip(axes[0], ['total_irrigation_mm', 'final_biomass_t_ha', 'water_stress_days'], strict=True):
        weights = [.1, .2, .3, .5]
        for season, rows in tradeoffs[tradeoffs.season.ne('mean')].groupby('season'):
            ax.plot(weights, rows.set_index('experiment_id').loc[configs, metric], '.--',
                    linewidth=.7, alpha=.55, label=season)
        ax.plot(weights, pooled.set_index('experiment_id').loc[configs, metric], 'ko-', label='Season mean')
        ax.set(xlabel='Irrigation penalty weight', ylabel=LABELS[metric], xticks=weights)
        ax.grid(alpha=.16)
    axes[0, 0].legend(fontsize=8)
    for ax, metric in zip(axes[1, :2], ['common_reference_return', 'total_reward'], strict=True):
        checkpoint_lines(ax, tables['checkpoint_aggregate'], configs, metric)
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].set_title('Each policy’s own objective')
    tradeoff(axes[1, 2], pooled, configs, ['moisture_threshold', 'fixed_schedule'])
    axes[1, 2].legend(fontsize=8)
    save(fig, directory / 'reward_engineering.png', 'Stage 3.4 · Irrigation penalty')


def plot_discount(tables, directory):
    configs = GROUPS['discount']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, metric in zip(axes[0], ['common_reference_return', 'total_irrigation_mm',
                                   'final_biomass_t_ha'], strict=True):
        checkpoint_lines(ax, tables['checkpoint_aggregate'], configs, metric)
    axes[0, 0].legend(fontsize=8)
    for ax, metric in zip(axes[1, :2], ['train/explained_variance', 'train/value_loss'], strict=True):
        ppo_lines(ax, tables['ppo_metrics'], configs, metric)
        ax.set_title('Discounted targets differ by gamma')
    transitions = tables['checkpoint_transitions'].query("season == 'mean' and reward_basis == 'common_reference_return'")
    for name in configs:
        rows = transitions[transitions.experiment_id.eq(name)]
        axes[1, 2].plot(rows.checkpoint_timestep, rows.drawdown, '.-', color=COLORS[name])
    axes[1, 2].set(xlabel='Checkpoint timestep', ylabel='Drawdown from preceding peak')
    axes[1, 2].grid(alpha=.16)
    save(fig, directory / 'discount_factor.png', 'Stage 3.4 · Discount horizon')

    trajectories = tables['evaluation_daily']
    fig, axes = plt.subplots(len(SEASONS), 2, figsize=(12, 9), sharex=True)
    for row, season in enumerate(SEASONS):
        for col, checkpoint in enumerate((30720, 102400)):
            ax = axes[row, col]
            block = trajectories[trajectories.season.eq(season) & trajectories.checkpoint_timestep.eq(checkpoint)]
            for name in configs:
                series = block[block.experiment_id.eq(name)]
                ax.plot(series.day, series.cumulative_irrigation_mm, color=COLORS[name], label=name)
            ax.set_title(f'{season} · {checkpoint:,} steps')
            ax.set_ylabel('Cumulative irrigation (mm)')
    for ax in axes[-1]:
        ax.set_xlabel('Growing day')
    axes[0, 0].legend(fontsize=8)
    save(fig, directory / 'discount_irrigation_timing.png', 'Stage 3.4 · Irrigation timing by discount horizon')


def plot_entropy(tables, directory):
    configs = GROUPS['entropy']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, metric in zip(axes[0, :2], ['train/std', 'entropy'], strict=True):
        ppo_lines(ax, tables['ppo_metrics'], configs, metric)
    axes[0, 0].legend(fontsize=8)
    stats = tables['behavior_comparisons']
    stats = stats[stats.season.isna()]
    for name in configs:
        rows = stats[stats.experiment_id.eq(name) & stats.metric.eq('clipped') & stats.period.notna()]
        axes[0, 2].plot(rows.period, rows['mean'], 'o-', color=COLORS[name], label=name)
    axes[0, 2].set(xlabel='Training fifth', ylabel='Raw clipping fraction', xticks=range(1, 6))
    checkpoint_lines(axes[1, 0], tables['checkpoint_aggregate'], configs, 'common_reference_return')
    for name in configs:
        final = tables['action_histograms'].query("experiment_id == @name and season.isna() and "
                                                  "checkpoint_timestep == 102400 and metric == 'executed_action'")
        axes[1, 1].stairs(final.fraction, np.r_[final.bin_left, final.bin_right.iloc[-1]], color=COLORS[name])
    axes[1, 1].set(xlabel='Final executed action (normalized)', ylabel='Fraction of deterministic days')
    locations = np.arange(len(configs))
    final = stats[stats.checkpoint_timestep.eq(102400)]
    for i, (metric, label) in enumerate([('lower_saturation', 'Lower ≤ −0.95'), ('upper_saturation', 'Upper ≥ 0.95')]):
        rows = final[final.metric.eq(metric)].set_index('experiment_id').loc[configs]
        axes[1, 2].bar(locations + .35 * (i - .5), rows['mean'], .34, label=label)
    axes[1, 2].set(xticks=locations, xticklabels=configs, ylabel='Final deterministic saturation')
    axes[1, 2].legend(fontsize=8)
    save(fig, directory / 'entropy_regularization.png', 'Stage 3.4 · Entropy and executed action')


def plot_overall(tables, directory):
    tradeoffs = tables['reward_tradeoffs']
    pooled = tradeoffs[tradeoffs.season.eq('mean')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    tradeoff(axes[0], pooled, EXPERIMENT_IDS, HEURISTICS)
    tradeoff(axes[1], pooled, EXPERIMENT_IDS, ['moisture_threshold', 'fixed_schedule'])
    axes[1].set_title('Detail around PPO and productive heuristics')
    axes[0].legend(fontsize=8, ncol=2)
    save(fig, directory / 'irrigation_biomass.png', 'Stage 3.4 · Final deterministic outcomes')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    finals = tables['experiment_summary'].set_index('experiment_id').loc[list(EXPERIMENT_IDS)]
    for ax, metric in zip(axes.flat, ['common_reference_return', 'water_stress_days', 'total_drainage_mm'], strict=False):
        locations = np.arange(len(finals))
        ax.bar(locations, finals[f'final_mean_{metric}'], color=[COLORS[name] for name in finals.index])
        ax.errorbar(locations, finals[f'final_mean_{metric}'], yerr=finals[f'final_season_sd_{metric}'],
                    fmt='none', ecolor='black', capsize=2)
        ax.set(xticks=locations, xticklabels=finals.index, ylabel=LABELS[metric])
    rows = tables['learning_stability'].query("season == 'mean' and reward_basis == 'common_reference_return'")
    rows = rows.set_index('experiment_id').loc[list(EXPERIMENT_IDS)]
    loc = np.arange(len(rows))
    axes[1, 1].bar(loc - .18, rows.max_drawdown, .35, label='Maximum drawdown')
    axes[1, 1].bar(loc + .18, rows.largest_adjacent_regression, .35, label='Largest checkpoint drop')
    axes[1, 1].set(xticks=loc, xticklabels=rows.index, ylabel='Return units')
    axes[1, 1].legend(fontsize=8)
    save(fig, directory / 'final_outcomes_stability.png', 'Stage 3.4 · Final means ± weather-season SD and checkpoint stability')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    matched = tables['season_matched_comparisons'].query("experiment_id_reference == 'moisture_threshold'")
    for ax, metric in zip(axes, ['common_reference_return', 'total_irrigation_mm', 'final_biomass_t_ha'], strict=True):
        values = matched[matched.metric.eq(metric)].pivot(index='experiment_id', columns='season', values='absolute_change')
        values = values.loc[list(EXPERIMENT_IDS), list(SEASONS)]
        limit = max(float(values.abs().max().max()), 1e-6)
        im = ax.imshow(values, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set(xticks=range(3), xticklabels=SEASONS, yticks=range(len(EXPERIMENT_IDS)), yticklabels=EXPERIMENT_IDS)
        ax.tick_params(axis='x', labelrotation=25)
        ax.set_title(LABELS[metric])
        fig.colorbar(im, ax=ax, shrink=.8)
    save(fig, directory / 'season_matched_differences.png', 'Stage 3.4 · Final PPO minus moisture-threshold heuristic')


def plot_stochastic(tables, directory):
    summary = tables['stochastic_diagnostics']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric in zip(axes.flat, ['total_reward', 'total_irrigation_mm', 'final_biomass_t_ha',
                                    'water_stress_days'], strict=True):
        rows = summary[summary.metric.eq(metric)]
        for season, frame in rows.groupby('season'):
            line, = ax.plot(frame.checkpoint_timestep, frame['mean'], '.-', label=f'{season} stochastic mean')
            ax.fill_between(frame.checkpoint_timestep, frame['min'], frame['max'], color=line.get_color(), alpha=.15)
            ax.plot(frame.checkpoint_timestep, frame.deterministic, 'o--', color=line.get_color(), markersize=3)
        ax.set(xlabel='Checkpoint timestep', ylabel=LABELS[metric])
    axes[0, 0].legend(fontsize=8, title='Dashed line shows deterministic policy')
    save(fig, directory / 'baseline_stochastic.png', 'Stage 3.4 · Baseline stochastic range across five seeds per season')


def plot_sensitivity(tables, directory):
    results = tables['policy_sensitivity']
    features = ['soil_water_fraction', 'reference_et_scaled', 'elapsed_fraction', 'precipitation_scaled']
    labels = ['Available soil water', 'Previous reference ET (mm)', 'Elapsed days', 'Previous precipitation (mm)']
    fig, axes = plt.subplots(len(GROUPS), len(features), figsize=(16, 10), sharey=True)
    for row, (family, configs) in enumerate(GROUPS.items()):
        for ax, feature, label in zip(axes[row], features, labels, strict=True):
            kept = results[(results.observation == feature) & (results.reference_season == SEASONS[0]) &
                           (results.stage == 'middle') & (results.checkpoint_timestep == 102400)]
            for name in configs:
                series = kept[kept.experiment_id.eq(name)]
                ax.plot(series.physical_input, series.predicted_irrigation_mm, color=COLORS[name], label=name)
            ax.set(xlabel=label, ylim=(-.5, 20.5))
        axes[row, 0].set_ylabel(f'{family.capitalize()} · Irrigation (mm/day)')
        axes[row, 0].legend(fontsize=8)
    save(fig, directory / 'policy_sensitivity.png',
         'Stage 3.4 · Final policy sensitivity · 2021–2022 mid-cycle reference')


def plot_comparison(tables, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plots = {'reward': plot_reward, 'discount': plot_discount, 'entropy': plot_entropy,
             'overall': plot_overall, 'stochastic': plot_stochastic, 'behavior': plot_sensitivity}
    for category, render in plots.items():
        destination = directory / category
        destination.mkdir()
        render(tables, destination)
