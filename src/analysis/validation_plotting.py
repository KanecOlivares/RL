"""Validation figures from recorded Stage 3.6 outcomes and trajectories."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.analysis.controlled_plotting import COLORS, LABELS
from src.analysis.followup_plotting import SEED_MARKERS
from src.analysis.plotting import save
from src.analysis.validation import CONFIGURATIONS, POLICY_NAMES, SEASON

THRESHOLD = 'moisture_threshold'
FIXED = 'fixed_schedule'
REFERENCES = {THRESHOLD: ('#705a87', '--'), FIXED: ('#a36b3f', ':')}
METRICS = ['total_irrigation_mm', 'final_biomass_t_ha', 'biomass_retention_percent',
           'water_stress_days', 'total_drainage_mm', 'common_reference_return']
LABELS = LABELS | {'biomass_retention_percent': 'Biomass retention (%)'}


def plot_outcomes(episodes, protocol, path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, metric in zip(axes.flat, METRICS, strict=True):
        for index, config in enumerate(CONFIGURATIONS):
            rows = episodes[episodes.experiment_id.eq(config)]
            for offset, (seed, marker) in enumerate(SEED_MARKERS.items()):
                value = rows.loc[rows.training_seed.eq(seed), metric]
                axis.scatter([index + .16 * (offset - 1)] * len(value), value, marker=marker,
                             color=COLORS[config], label=f'Seed {seed}' if index == 0 else None)
            if not rows.empty:
                axis.hlines(rows[metric].mean(), index - .22, index + .22, color='black', linewidth=1.2)
        if metric == 'biomass_retention_percent':
            axis.axhline(protocol['minimum_biomass_retention_percent'], color='#9b433c', linestyle='--',
                         label='Eligibility floor')
            axis.axhline(100, color=REFERENCES[THRESHOLD][0], linestyle=':', label='Threshold biomass')
            axis.legend(fontsize=7)
        else:
            for key, (color, style) in REFERENCES.items():
                values = episodes.loc[episodes.experiment_id.eq(key), metric]
                if len(values) == 1:
                    axis.axhline(values.iloc[0], color=color, linestyle=style, label=POLICY_NAMES[key])
        axis.set(xticks=range(len(CONFIGURATIONS)), xticklabels=[POLICY_NAMES[key] for key in CONFIGURATIONS],
                 ylabel=LABELS[metric])
        axis.grid(axis='y', alpha=.2)
    axes[0, 0].legend(fontsize=7, ncol=2)
    save(fig, path, f'Validation {SEASON} · seed-level outcomes and configuration means (bars)')


def plot_tradeoff(episodes, path):
    fig, axis = plt.subplots(figsize=(8, 5))
    for key, group in episodes.groupby('experiment_id'):
        if key not in (*CONFIGURATIONS, *REFERENCES):
            continue
        if key in REFERENCES:
            axis.scatter(group.total_irrigation_mm, group.final_biomass_t_ha, marker='D',
                         color=REFERENCES[key][0], label=POLICY_NAMES[key], s=50)
            continue
        for seed, row in group.groupby('training_seed'):
            axis.scatter(row.total_irrigation_mm, row.final_biomass_t_ha, color=COLORS[key],
                         marker=SEED_MARKERS[seed], alpha=.75)
    axis.set(xlabel=LABELS['total_irrigation_mm'], ylabel=LABELS['final_biomass_t_ha'])
    axis.grid(alpha=.2)
    handles, _ = axis.get_legend_handles_labels()
    handles.extend(Line2D([], [], linestyle='none', marker='o', color=COLORS[key], label=POLICY_NAMES[key])
                   for key in CONFIGURATIONS)
    groups = axis.legend(handles=handles, loc='lower right', ncol=2)
    axis.add_artist(groups)
    axis.legend(handles=[Line2D([], [], linestyle='none', marker=marker, color='.35', label=f'Seed {seed}')
                         for seed, marker in SEED_MARKERS.items()], loc='center right')
    save(fig, path, f'Validation {SEASON} · biomass and irrigation')


def plot_development(data, path):
    metrics = [metric for metric in METRICS if metric != 'biomass_retention_percent']
    data = data[data.season_reference.eq('train_mean')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, metric in zip(axes.flat, metrics):
        rows = data[data.metric.eq(metric)]
        for index, key in enumerate(CONFIGURATIONS):
            for row in rows[rows.experiment_id.eq(key)].itertuples():
                offset = list(SEED_MARKERS).index(row.training_seed) * .10
                axis.plot([index - .27 + offset, index + .07 + offset], [row.reference, row.value],
                          marker=SEED_MARKERS[row.training_seed], color=COLORS[key], linewidth=1, alpha=.75)
        labels = [f'{POLICY_NAMES[key]}\nTrain → Val' for key in CONFIGURATIONS]
        axis.set(xticks=range(len(CONFIGURATIONS)), xticklabels=labels, ylabel=LABELS[metric])
        axis.grid(axis='y', alpha=.2)
    axes.flat[-1].axis('off')
    for seed, marker in SEED_MARKERS.items():
        axes.flat[-1].plot([], [], marker=marker, label=f'Seed {seed}', color='.35')
    axes.flat[-1].legend(loc='center')
    save(fig, path, f'Development season mean to {SEASON} validation · same checkpoint and seed')


def plot_daily(data, path):
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    sample = data[data.training_seed.eq(42) | data.experiment_id.eq(THRESHOLD)]
    for key, rows in sample.groupby('experiment_id'):
        color = COLORS[key] if key in CONFIGURATIONS else REFERENCES[key][0]
        for axis, metric in zip(axes[:3], ['actual_irrigation_mm', 'soil_water_fraction', 'biomass_t_ha'], strict=True):
            axis.plot(rows.day, rows[metric], label=POLICY_NAMES[key], color=color, alpha=.85)
    rain = data.drop_duplicates('day')
    if rain.precipitation_mm.gt(0).any():
        axes[-1].bar(rain.day, rain.precipitation_mm, color='#698eab', width=.9)
    else:
        axes[-1].plot(rain.day, rain.precipitation_mm, color='#698eab', linewidth=1.5)
        axes[-1].set(ylim=(-.05, .65), yticks=[0])
        axes[-1].text(.5, .55, '0 mm across the growing cycle', transform=axes[-1].transAxes, ha='center')
    for axis, label in zip(axes, ['Irrigation (mm/day)', 'Available soil water', 'Dry biomass (t/ha)',
                                 'Rainfall (mm/day)'], strict=True):
        axis.set_ylabel(label)
        axis.grid(axis='y', alpha=.18)
    axes[0].legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel('Growing-cycle day')
    save(fig, path, f'Validation {SEASON} · seed 42 and the moisture-threshold heuristic')


def plot_validation(tables, output, protocol):
    output.mkdir(exist_ok=True)
    episodes = tables['validation_policy_results'].query('valid_episode')
    plot_outcomes(episodes, protocol, output / 'validation_outcomes.png')
    plot_tradeoff(episodes, output / 'biomass_irrigation.png')
    plot_development(tables['development_validation_comparison'], output / 'development_validation.png')
    plot_daily(tables['validation_daily'], output / 'daily_trajectories.png')
