"""Consolidated figures for convergence and independent-seed reproducibility."""
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.controlled_plotting import COLORS, LABELS
from src.analysis.convergence import LIMITS
from src.analysis.followup import ANCHORS, BUDGET, CONFIGURATIONS, TRAINING_SEEDS
from src.analysis.plotting import save

NAMES = dict(Control='Control', E2B='Gamma 0.999', E1B='Irrigation 0.3', E1C='Irrigation 0.5')
OUTCOMES = ['common_reference_return', 'total_irrigation_mm', 'final_biomass_t_ha',
            'water_stress_days', 'total_drainage_mm']
SEED_MARKERS = dict(zip(TRAINING_SEEDS, ['o', 's', '^'], strict=True))
SEED_STYLES = dict(zip(TRAINING_SEEDS, ['-', '--', ':'], strict=True))


def checkpoint_axis(ax, label, *, boundary=False):
    ax.set(xlabel='Cumulative environment steps (thousands)', ylabel=label)
    if boundary:
        ax.axvline(BUDGET / 1000, color='.45', linestyle='--', linewidth=1)
    ax.grid(alpha=.2)


def plot_convergence(tables, directory):
    directory.mkdir(parents=True, exist_ok=True)
    means = tables['checkpoint_evaluation'].groupby(['experiment_id', 'checkpoint_timestep'])[OUTCOMES].mean()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, metric in zip(axes.flat, OUTCOMES):
        for key in CONFIGURATIONS:
            data = means.loc[key, metric]
            ax.plot(data.index / 1000, data, '.-', label=NAMES[key], color=COLORS[key])
        checkpoint_axis(ax, LABELS[metric], boundary=True)
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), title='Three-season means', loc='center')

    save(fig, directory / 'checkpoint_outcomes.png', 'Checkpoint outcomes · dashed line at resumption')

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for col, (table_name, title) in enumerate([
        ('policy_change_metrics', 'Fixed observations'), ('trajectory_change_metrics', 'Weather-matched trajectories')
    ]):
        data = tables[table_name]
        pooled = data[data['level' if col == 0 else 'season'].eq('mean')]
        for row, (stat, label) in enumerate([('mae_mm', 'Mean absolute change (mm)'), ('p95_mm', '95th percentile (mm)')]):
            ax = axes[row, col]
            for key, group in pooled.groupby('experiment_id'):
                ax.plot(group.checkpoint_timestep / 1000, group[stat], '.-', color=COLORS[key], label=NAMES[key])
            if row == 0:
                ax.set_title(title)
                ax.axhline(.5, linewidth=1, linestyle=':', color='black')
            checkpoint_axis(ax, label, boundary=True)
    axes[0, 0].legend(fontsize=8)
    save(fig, directory / 'behavioral_changes.png', 'Adjacent checkpoint irrigation differences')

    windows = tables['convergence_windows'].query("season == 'mean'")
    fig, axes = plt.subplots(len(CONFIGURATIONS), 1, figsize=(13, 9), sharex=True)
    for key, ax in zip(CONFIGURATIONS, axes, strict=True):
        selected = windows[windows.experiment_id.eq(key)]
        for row, criterion in enumerate(LIMITS):
            visits = selected[selected.criterion.eq(criterion)]
            ax.scatter(visits.end_timestep / 1000, [row] * len(visits), c=np.where(visits.passes, '#288572', '#b55c51'),
                       marker='s', s=36)
        ax.set(yticks=range(len(LIMITS)), yticklabels=list(LIMITS), title=NAMES[key])
        checkpoint_axis(ax, '', boundary=True)

    save(fig, directory / 'convergence_windows.png', 'Four-checkpoint stability by window end · green passes, red falls outside criterion')
    sensitivity_figure(tables['policy_sensitivity'], directory / 'sensitivity.png', continuation=True)


def sensitivity_figure(curves, path, *, continuation):
    features = [('soil_water_fraction', 'Soil water (fraction)'),
                ('precipitation_scaled', 'Previous rainfall (mm)'),
                ('reference_et_scaled', 'Previous reference ET (mm)')]
    panel = curves[curves.reference_season.eq('2022-2023') & curves.stage.eq('middle')]
    fig, axes = plt.subplots(4, 3, figsize=(13, 10), sharex='col', sharey=True)
    for row, key in enumerate(CONFIGURATIONS):
        for col, (feature, label) in enumerate(features):
            ax = axes[row, col]
            group = panel[panel.experiment_id.eq(key) & panel.observation.eq(feature)]
            identity = 'checkpoint_timestep' if continuation else 'training_seed'
            levels = ANCHORS if continuation else TRAINING_SEEDS
            for level, style in zip(levels, SEED_STYLES.values(), strict=True):
                chosen = group[group[identity].eq(level)].sort_values('physical_input')
                if not chosen.empty:
                    ax.plot(chosen.physical_input, chosen.predicted_irrigation_mm, style,
                            label=f'{level:,} steps' if continuation else f'Seed {level}', color=COLORS[key])
            if col == 0:
                ax.set_ylabel(f'{NAMES[key]}\nIrrigation (mm)')
            if row == len(CONFIGURATIONS) - 1:
                ax.set_xlabel(label)
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)

    save(fig, path, 'Controlled observation sensitivity · one shared middle-stage reference state')


def plot_reproducibility(tables, directory):
    directory.mkdir(parents=True, exist_ok=True)
    progress = tables['seed_learning_curves']
    stats = tables['checkpoint_seed_statistics'].query("metric == 'common_reference_return'")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    for key, ax in zip(CONFIGURATIONS, axes.flat, strict=True):
        for seed, group in progress[progress.experiment_id.eq(key)].groupby('training_seed'):
            ax.plot(group.checkpoint_timestep / 1000, group.common_reference_return, SEED_STYLES[seed],
                    color=COLORS[key], label=f'Seed {seed}', alpha=.8)
        summary = stats[stats.experiment_id.eq(key)].sort_values('checkpoint_timestep')
        x = summary.checkpoint_timestep / 1000
        ax.plot(x, summary['mean'], color='black', linewidth=1.5, label='Seed mean')
        ax.fill_between(x, summary['mean'] - summary.sample_sd, summary['mean'] + summary.sample_sd,
                        color='gray', alpha=.16, label='±1 sample SD across seeds')
        checkpoint_axis(ax, LABELS['common_reference_return'])
        ax.set_title(NAMES[key])
    axes.flat[0].legend(fontsize=8)

    save(fig, directory / 'seed_learning_curves.png', 'Learning progression by independent seed · each curve averages three seasons')

    final = tables['seed_level_results']
    stability = tables['learning_stability'].query("season == 'mean' and reward_basis == 'common_reference_return'")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, metric in zip(axes.flat, ['max_drawdown', *OUTCOMES[1:]]):
        data = stability if metric == 'max_drawdown' else final
        for i, key in enumerate(CONFIGURATIONS):
            for seed, marker in SEED_MARKERS.items():
                value = data.loc[data.experiment_id.eq(key) & data.training_seed.eq(seed), metric]
                ax.scatter([i + (TRAINING_SEEDS.index(seed) - 1) * .14] * len(value), value, marker=marker,
                           color=COLORS[key], label=f'Seed {seed}' if i == 0 else None)
        ax.set(xticks=range(len(CONFIGURATIONS)), xticklabels=[NAMES[key] for key in CONFIGURATIONS],
               ylabel=LABELS.get(metric, 'Maximum checkpoint drawdown'))
        ax.tick_params(axis='x', labelrotation=18)
        ax.grid(axis='y', alpha=.2)
    ax = axes.flat[-1]
    for key in CONFIGURATIONS:
        for seed, marker in SEED_MARKERS.items():
            group = final[final.experiment_id.eq(key) & final.training_seed.eq(seed)]
            ax.scatter(group.total_irrigation_mm, group.final_biomass_t_ha, color=COLORS[key], marker=marker)
    ax.set(xlabel=LABELS['total_irrigation_mm'], ylabel=LABELS['final_biomass_t_ha'])
    axes.flat[0].legend(fontsize=8)

    save(fig, directory / 'seed_outcomes.png', 'Drawdown and final outcomes · each point represents one independent seed')

    matched = tables['matched_seed_differences']
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    pairs = [('E2B', 'Control'), ('E1B', 'Control'), ('E1C', 'Control'), ('E1C', 'E1B')]
    for ax, metric in zip(axes.flat, OUTCOMES):
        for i, (key, reference) in enumerate(pairs):
            group = matched[matched.experiment_id.eq(key) & matched.experiment_id_reference.eq(reference) &
                            matched.metric.eq(metric)]
            for row in group.itertuples():
                ax.scatter(i + (TRAINING_SEEDS.index(row.training_seed) - 1) * .14, row.absolute_change,
                           color=COLORS[key], marker=SEED_MARKERS[row.training_seed])
        ax.axhline(0, color='.5', linewidth=1)
        ax.set(xticks=range(len(pairs)), xticklabels=[f'{left} − {right}' for left, right in pairs],
               ylabel=LABELS[metric])
        ax.tick_params(axis='x', labelrotation=18)
    axes.flat[-1].axis('off')

    save(fig, directory / 'seed_matched_differences.png', 'Seed-matched outcome differences · unweighted mean of weather-matched differences')

    predictions = tables['cross_seed_policy_predictions'].sort_values(
        ['reference_season', 'stage', 'obs_before_soil_water_fraction', 'reference_id'])
    order = predictions.reference_id.drop_duplicates()
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True, sharey=True)
    for key, ax in zip(CONFIGURATIONS, axes, strict=True):
        for seed, group in predictions[predictions.experiment_id.eq(key)].groupby('training_seed'):
            values = group.set_index('reference_id').loc[order].predicted_irrigation_mm
            ax.plot(range(len(values)), values, SEED_STYLES[seed], color=COLORS[key], label=f'Seed {seed}')
        ax.set(title=NAMES[key], ylabel='Irrigation (mm)', ylim=(-.5, 20.5))
    axes[0].legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel('Shared observation index (ordered by training season, stage and soil water)')

    save(fig, directory / 'shared_policy_predictions.png', 'Deterministic policy predictions on the same observations')
    sensitivity_figure(tables['policy_sensitivity'], directory / 'sensitivity.png', continuation=False)
