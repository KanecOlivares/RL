"""Describe action distributions, observations, and decisions through time."""
from itertools import combinations

import numpy as np
import pandas as pd

from src.agents.metrics import OBSERVATIONS
from src.analysis.statistics import correlation, describe

FEATURES = {
    'soil_water_fraction': ('Available soil water (fraction)', 1),
    'elapsed_fraction': ('Growing cycle elapsed (days)', 120),
    'canopy_cover': ('Canopy cover (fraction)', 1),
    'mean_temperature_scaled': ('Previous mean temperature (°C)', 40),
    'precipitation_scaled': ('Previous precipitation (mm)', 20),
    'reference_et_scaled': ('Previous reference ET (mm)', 10),
}
ACTION_DISTRIBUTIONS = ['raw_action', 'executed_action', 'requested_irrigation_mm', 'actual_irrigation_mm']


def stage(elapsed_days, maturity_days):
    return pd.cut(elapsed_days / maturity_days, [-np.inf, 1/3, 2/3, np.inf],
                  labels=['early', 'middle', 'late'], right=False)


def behavior_inputs(daily, maximum, maturity_days):
    data = daily.copy()
    for feature, (_, scale) in FEATURES.items():
        data[feature + '_input'] = data[f'obs_before_{feature}'] * scale
    data['stage'] = stage(data['elapsed_fraction_input'].round(), maturity_days)
    data['lower_saturation'] = data.executed_action <= -.95
    data['upper_saturation'] = data.executed_action >= .95
    data['clipped'] = (data.raw_action.abs() > 1).where(data.raw_action.notna())
    data['zero_irrigation'] = data.actual_irrigation_mm == 0
    data['maximum_irrigation'] = data.actual_irrigation_mm == maximum
    data['zero_requested'] = data.requested_irrigation_mm == 0
    data['maximum_requested'] = data.requested_irrigation_mm == maximum
    return data


def behavior_tables(train, evaluation, maximum, bins=10, *, raw_bounds=None):
    if bins < 2:
        raise ValueError('At least two observation bins are required')
    tables = {name: [] for name in ('action_statistics', 'action_histograms',
                                    'observation_action_statistics', 'observation_action_bins',
                                    'observation_action_correlations', 'observation_correlation_matrix',
                                    'stage_action_relationships')}
    obs_fields = [f'{name}_input' for name in OBSERVATIONS]
    fields = ACTION_DISTRIBUTIONS + ['lower_saturation', 'upper_saturation', 'clipped',
                                    'zero_irrigation', 'maximum_irrigation', 'zero_requested', 'maximum_requested']
    if raw_bounds is None:
        raw = train.raw_action.dropna()
        raw_bounds = (min(-1, raw.min()), max(1, raw.max()))
    hist_edges = {key: np.linspace(*limits, 41) for key, limits in zip(
        ACTION_DISTRIBUTIONS, [raw_bounds, (-1, 1), (0, maximum), (0, maximum)], strict=True)}
    bounds = {field: (min(train[field].min(), evaluation[field].min()),
                      max(train[field].max(), evaluation[field].max())) for field in obs_fields}
    for source, frame, grouping in [('training', train, 'period'), ('evaluation', evaluation, 'checkpoint_timestep')]:
        for group in ([], [grouping], ['season'], [grouping, 'season']):
            if group:
                partitions = frame.groupby(group, observed=True, sort=True)
            else:
                partitions = [((), frame)]
            for values, part in partitions:
                if not isinstance(values, tuple):
                    values = (values,)
                identity = dict(source=source, **dict(zip(group, values, strict=True)))
                tagged = part[fields + obs_fields].assign(**identity)
                for name, metrics in [('action_statistics', fields), ('observation_action_statistics', obs_fields)]:
                    summaries = describe(tagged, list(identity), metrics)
                    tables[name].extend(summaries.to_dict('records'))
                for metric, edges in hist_edges.items():
                    sample = part[metric].dropna()
                    if not sample.empty:
                        counts, _ = np.histogram(sample, bins=edges)
                        tables['action_histograms'].extend(dict(
                            **identity, metric=metric, bin_left=left, bin_right=right, count=int(count),
                            fraction=count / len(sample)) for left, right, count in zip(edges[:-1], edges[1:], counts))
                for field in obs_fields:
                    x = part[field]
                    for outcome in ('executed_action', 'actual_irrigation_mm'):
                        tables['observation_action_correlations'].append(dict(
                            **identity, observation=field, outcome=outcome, **correlation(x, part[outcome])))
                    # Use identical bins in all slices and include constant observations.
                    lower, upper = bounds[field]
                    edges = np.linspace(lower, upper, bins + 1) if lower < upper else [lower - .5, upper + .5]
                    groups = pd.cut(x, edges, include_lowest=True, labels=False)
                    summary = part.groupby(groups, observed=True).actual_irrigation_mm.agg(['count', 'mean', 'std'])
                    for index, row in summary.iterrows():
                        tables['observation_action_bins'].append(dict(
                            **identity, observation=field, bin_left=edges[index], bin_right=edges[index + 1],
                            count=int(row['count']), mean_irrigation_mm=row['mean'], std_irrigation_mm=row['std']))
                for x, y in combinations([*obs_fields, 'executed_action'], 2):
                    tables['observation_correlation_matrix'].append(dict(
                        **identity, x=x, y=y, **correlation(part[x], part[y])))
        # Stratify by growing stage and weather season to expose some confounding.
        for (value, season, phase), part in frame.groupby([grouping, 'season', 'stage'], observed=True):
            for field in obs_fields:
                tables['stage_action_relationships'].append(dict(
                    source=source, **{grouping: value}, season=season, stage=phase, observation=field,
                    **correlation(part[field], part.actual_irrigation_mm)))
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}


def temporal_tables(evaluation):
    keys = ['checkpoint_timestep', 'season']
    days = evaluation.sort_values([*keys, 'day']).copy()
    grouped = days.groupby(keys, sort=False)
    days['cumulative_irrigation_mm'] = grouped.actual_irrigation_mm.cumsum()
    days['cumulative_reward'] = grouped.total_reward.cumsum()
    rows = []
    for (checkpoint, season), episode in days.groupby(keys, sort=False):
        for phase, part in [('all', episode), *episode.groupby('stage', observed=True)]:
            action = part.actual_irrigation_mm
            wet = part.precipitation_scaled_input > 0
            dry_soil = part.soil_water_fraction_input < .5
            rows.append(dict(checkpoint_timestep=checkpoint, season=season, stage=phase,
                days=len(part), irrigation_mean_mm=action.mean(), irrigation_sd_mm=action.std(),
                irrigation_range_mm=action.max() - action.min(),
                dry_soil_days=int(dry_soil.sum()), dry_soil_mean_irrigation_mm=action[dry_soil].mean(),
                other_soil_mean_irrigation_mm=action[~dry_soil].mean(),
                days_after_rain=int(wet.sum()), post_rain_mean_irrigation_mm=action[wet].mean(),
                otherwise_mean_irrigation_mm=action[~wet].mean(),
                action_lag1=correlation(action.iloc[:-1], action.iloc[1:])['pearson'],
                action_lag7=correlation(action.iloc[:-7], action.iloc[7:])['pearson'],
                lower_saturation=part.lower_saturation.mean(), upper_saturation=part.upper_saturation.mean(),
                drainage_mm=part.drainage_mm.sum(), stress_days=(part.water_stress > 0).sum()))
    return days, pd.DataFrame(rows)
