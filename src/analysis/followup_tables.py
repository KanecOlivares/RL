"""Convergence and independent-seed tables from archived policies and trajectories."""
from itertools import combinations

import numpy as np
import pandas as pd

from src.agents.metrics import OBSERVATIONS
from src.analysis.behavior import behavior_inputs, temporal_tables
from src.analysis.controlled import SEASONS
from src.analysis.controlled_metrics import MATCHED_METRICS, METRICS, stability
from src.analysis.convergence import difference_stats, policy_difference, trajectory_difference
from src.analysis.followup import ANCHORS, BUDGET, EXTENDED
from src.analysis.statistics import correlation, describe, differences

IDENTITY = ['experiment_id', 'training_seed']
OUTCOME_METRICS = [*METRICS, 'min_action', 'max_action']
REGRESSION_LIMIT = 2.


def concatenate(parts):
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def collect(tables, part, **identity):
    for name, table in part.items():
        tables.setdefault(name, []).append(table.assign(**identity))


def learning_tables(episodes):
    all_runs = []
    all_transitions = []
    for seed, group in episodes.groupby('training_seed'):
        summary, transitions = stability(group)
        all_runs.append(summary.assign(training_seed=seed))
        all_transitions.append(transitions.assign(training_seed=seed))
    return concatenate(all_runs), concatenate(all_transitions)


def extended_outcomes(episodes):
    columns = [*IDENTITY, 'season', 'checkpoint_timestep', *OUTCOME_METRICS]
    anchors = episodes.loc[episodes.checkpoint_timestep.isin(ANCHORS), columns]
    aggregate = anchors.groupby([*IDENTITY, 'checkpoint_timestep'], as_index=False)[OUTCOME_METRICS].mean()
    anchors = pd.concat([anchors, aggregate.assign(season='mean')], ignore_index=True)
    start = anchors[anchors.checkpoint_timestep.eq(BUDGET)]
    changes = differences(anchors[anchors.checkpoint_timestep.gt(BUDGET)], [*IDENTITY, 'season'],
                          start, OUTCOME_METRICS, 'checkpoint_timestep')
    return anchors, changes


def seed_outcomes(episodes):
    if episodes.checkpoint_timestep.gt(BUDGET).any():
        raise ValueError('Independent-seed analysis requires the equal 102,400-step budget')
    keys = [*IDENTITY, 'run_id', 'checkpoint_timestep']
    if episodes.duplicated([*IDENTITY, 'checkpoint_timestep', 'season']).any():
        raise ValueError('Expected exactly one independent run per configuration, seed and season')
    panels = episodes.groupby(keys).season.agg(set)
    if not panels.map(lambda seasons: seasons == set(SEASONS)).all():
        raise ValueError('Every independent policy must use all three matching seasons')
    progress = episodes.groupby(keys, as_index=False)[OUTCOME_METRICS].mean()
    # Missing efficiency at zero irrigation remains undefined for the season-averaged metric.
    complete = episodes.groupby(keys)[OUTCOME_METRICS].count().eq(len(SEASONS))
    progress = progress.set_index(keys)
    progress[OUTCOME_METRICS] = progress[OUTCOME_METRICS].where(complete)
    progress = progress.reset_index()
    final = progress[progress.checkpoint_timestep.eq(BUDGET)]
    by_season = episodes[episodes.checkpoint_timestep.eq(BUDGET)]
    if len(final) != len(episodes[IDENTITY].drop_duplicates()):
        raise ValueError('Every independent policy requires a complete final checkpoint')
    return final, by_season, progress


def seed_statistics(frame, keys, metrics):
    result = describe(frame, keys, metrics)
    return result.assign(range=result['max'] - result['min']).rename(
        columns={'count': 'training_seed_count', 'std': 'sample_sd'})


def matched_outcomes(frame, metrics):
    keys = ['training_seed', 'season']
    frame = frame[[*keys, 'experiment_id', *metrics]].copy()
    frame[metrics] = frame[metrics].apply(pd.to_numeric).astype(float)
    pairs = [('E2B', 'Control'), ('E1B', 'Control'), ('E1C', 'Control'), ('E1C', 'E1B')]
    pieces = []
    for value, reference in pairs:
        other = frame[frame.experiment_id.eq(reference)]
        aligned_keys = set(map(tuple, other[keys].to_numpy()))
        chosen = frame[frame.experiment_id.eq(value)]
        chosen = chosen[[tuple(row) in aligned_keys for row in chosen[keys].to_numpy()]]
        if not chosen.empty:
            pieces.append(differences(chosen, keys, other, metrics, 'experiment_id'))
    return concatenate(pieces)


def matched_seed_statistics(matched):
    if matched.empty:
        return pd.DataFrame(), pd.DataFrame()
    keys = ['experiment_id', 'experiment_id_reference', 'metric', 'training_seed']
    measures = ['absolute_change', 'percentage_change']
    grouped = matched.groupby(keys)
    means = grouped[measures].mean()
    means = means.where(grouped[measures].count().eq(grouped.size(), axis=0))
    means = means.reset_index()
    long = []
    for comparison_metric, group in means.groupby('metric'):
        long.append(seed_statistics(group, keys[:2], measures).assign(outcome=comparison_metric))
    return means, concatenate(long)


def behavior_outputs(daily, maximum, maturity):
    data = behavior_inputs(daily, maximum, maturity)
    _, timing = temporal_tables(data)
    associations, distributions = [], []
    edges = np.linspace(0, maximum, 21)
    for (step, season), group in data.groupby(['checkpoint_timestep', 'season']):
        for phase, days in [('all', group), *group.groupby('stage', observed=True)]:
            for feature in OBSERVATIONS:
                associations.append(dict(checkpoint_timestep=step, season=season, stage=phase, observation=feature,
                    **correlation(days[feature + '_input'], days.actual_irrigation_mm)))
        counts, _ = np.histogram(group.requested_irrigation_mm, bins=edges)
        distributions.extend(dict(checkpoint_timestep=step, season=season, lower_mm=left, upper_mm=right,
                                  count=count, fraction=count / len(group))
                             for left, right, count in zip(edges[:-1], edges[1:], counts, strict=True))
    return dict(irrigation_timing=timing, action_histograms=pd.DataFrame(distributions),
                observation_action_relationships=pd.DataFrame(associations))


def behavioral_pairs(predictions, trajectories, sensitivity):
    shared, dates, response = [], [], []
    grid_keys = ['reference_id', 'observation', 'normalized_input']
    for experiment, group in predictions.groupby('experiment_id'):
        for left_seed, right_seed in combinations(sorted(group.training_seed.unique()), 2):
            identity = dict(experiment_id=experiment, left_seed=left_seed, right_seed=right_seed)
            def select(frame, seed):
                return frame[frame.experiment_id.eq(experiment) & frame.training_seed.eq(seed)]
            shared.extend(identity | row for row in policy_difference(
                select(group, left_seed), select(group, right_seed)))
            dates.extend(identity | row for row in trajectory_difference(
                select(trajectories, left_seed), select(trajectories, right_seed)))
            left_grid, right_grid = select(sensitivity, left_seed), select(sensitivity, right_seed)
            paired = left_grid.merge(right_grid[grid_keys + ['predicted_irrigation_mm']], on=grid_keys,
                                     how='outer', validate='one_to_one', suffixes=('', '_right'), indicator=True)
            if not paired._merge.eq('both').all():
                raise ValueError('Sensitivity grids must match across training seeds')
            paired['difference'] = (paired.predicted_irrigation_mm - paired.predicted_irrigation_mm_right).abs()
            response.extend(identity | {'observation': feature, 'stage': phase, **difference_stats(part.difference)}
                            for (feature, phase), part in paired.groupby(['observation', 'stage']))
    return dict(cross_seed_policy_differences=pd.DataFrame(shared),
                cross_seed_trajectory_differences=pd.DataFrame(dates),
                cross_seed_sensitivity_differences=pd.DataFrame(response))


def diagnostic_selection(transitions, *, continuation):
    allowed = EXTENDED if continuation else range(1, BUDGET + 1)
    eligible = transitions[transitions.reward_basis.eq('common_reference_return') &
                           transitions.checkpoint_timestep.isin(allowed) &
                           transitions.return_change.le(-REGRESSION_LIMIT)]
    if eligible.empty:
        return None
    worst = eligible.sort_values(['return_change', 'checkpoint_timestep', 'season']).iloc[0]
    steps = sorted({0, *transitions.checkpoint_timestep.unique()})
    index = steps.index(worst.checkpoint_timestep)
    return dict(focal_timestep=int(worst.checkpoint_timestep), triggering_season=worst.season,
                adjacent_return_change=float(worst.return_change),
                checkpoints=[int(step) for step in steps[index - 1:index + 2]])
