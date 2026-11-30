"""Learning progression and fixed-season outcome comparisons."""
from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd

from src.analysis.checkpoints import read_json
from src.analysis.statistics import describe, differences, periods, rolling, safe_ratio
from src.environment.weather import ROOT

OUTCOMES = [
    'total_reward', 'episode_days', 'total_irrigation_mm', 'total_precipitation_mm',
    'final_biomass_t_ha', 'total_drainage_mm', 'water_stress_days', 'mean_soil_water_fraction',
    'total_growth_reward', 'total_irrigation_penalty', 'total_stress_penalty', 'biomass_per_irrigation',
]
ACTIONS = ['mean_action', 'action_std', 'min_action', 'max_action',
           'lower_saturation_fraction', 'upper_saturation_fraction']
METRICS = OUTCOMES + ACTIONS


def with_efficiency(frame):
    return frame.assign(biomass_per_irrigation=safe_ratio(frame.final_biomass_t_ha, frame.total_irrigation_mm))


def training_tables(daily, episodes, manifest, window):
    start, end = manifest['starting_timestep'], manifest['ending_timestep']
    episode_period, edges = periods(episodes.end_timestep, start, end)
    day_period, _ = periods(daily.training_timestep, start, end)
    daily = daily.assign(period=day_period)
    episodes = with_efficiency(episodes).assign(period=episode_period)
    episodes = episodes.join(rolling(episodes.total_reward, window))
    overall = describe(episodes.assign(season='all'), ['period', 'season'], METRICS)
    by_season = describe(episodes, ['period', 'season'], METRICS)
    # Count episode starts as weather draws, including the final incomplete episode.
    starts = daily.loc[daily.day == 1, ['period', 'season']]
    start_counts = starts.value_counts().rename('episode_starts')
    completed = episodes[['period', 'season']].value_counts().rename('completed_episodes')
    counts = pd.concat([start_counts, completed], axis=1).fillna(0).astype(int).reset_index()
    terminations = episodes.groupby(['period', 'season', 'termination_reason'], observed=True).size()
    return daily, episodes, edges, {
        'training_period_statistics': pd.concat([overall, by_season], ignore_index=True),
        'training_period_seasons': counts,
        'training_termination_counts': terminations.rename('count').reset_index(),
        'training_episodes': episodes,
    }


def checkpoint_tables(episodes):
    aggregate = describe(episodes, ['run_id', 'checkpoint_timestep'], METRICS)
    steps = sorted(episodes.checkpoint_timestep.unique())
    comparisons = []
    for step in steps[:-1]:
        source = episodes[episodes.checkpoint_timestep == step]
        later = episodes[episodes.checkpoint_timestep > step]
        comparisons.append(differences(later, ['run_id', 'season'], source, METRICS, 'checkpoint_timestep'))
    ordered = episodes.sort_values('checkpoint_timestep')
    groups = ordered.groupby(['run_id', 'season'], sort=False)
    transitions = ordered[['run_id', 'season', 'checkpoint_timestep']].copy()
    transitions['previous_checkpoint_timestep'] = groups.checkpoint_timestep.shift().astype('Int64')
    for metric in OUTCOMES:
        transitions[metric + '_change'] = groups[metric].diff()
    transitions = transitions.dropna(subset=['previous_checkpoint_timestep'])
    improves = transitions.total_reward_change > 0
    transitions['higher_return_lower_biomass'] = improves & (transitions.final_biomass_t_ha_change < -1e-6)
    transitions['higher_return_more_drainage'] = improves & (transitions.total_drainage_mm_change > 1e-6)
    transitions['higher_return_more_stress_days'] = improves & (transitions.water_stress_days_change > 0)
    return {
        'checkpoint_evaluation': episodes,
        'checkpoint_aggregate': aggregate,
        'checkpoint_comparisons': pd.concat(comparisons, ignore_index=True) if comparisons else
        pd.DataFrame(columns=['run_id', 'season', 'checkpoint_timestep', 'checkpoint_timestep_reference',
                              'metric', 'value', 'reference', 'absolute_change', 'percentage_change']),
        'checkpoint_transitions': transitions,
    }


def diagnostic_comparison(manifest, episodes, source=ROOT / 'results/verification'):
    source = Path(source)
    if not (source / 'manifest.json').is_file():
        return {}, {'compatible': False, 'reason': 'Stage 1 diagnostic manifest unavailable'}
    diagnostic = read_json(source / 'manifest.json')
    settings = manifest['environment']
    hashes = diagnostic['sha256']
    compatibility = {
        'same_training_seasons': set(diagnostic['seasons']) == set(manifest['training_seasons']),
        'same_weather_hash': hashes[settings['weather']] == settings['weather_sha256'],
        'same_environment_and_initialization': bool(manifest.get('control_file_sha256')) and
        all(hashes.get(name) == digest for name, digest in manifest['control_file_sha256'].items()),
        'same_simulator_version': diagnostic['packages']['aquacrop'] == manifest['dependencies']['aquacrop'],
        'diagnostics_train_only': diagnostic['held_out_seasons_simulated'] is False,
        'diagnostic_policy_source': hashes['scripts/validate_environment.py'] == sha256(
            (ROOT / 'scripts/validate_environment.py').read_bytes()).hexdigest(),
    }
    status = {'compatible': all(compatibility.values()), 'checks': compatibility,
              'source': str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source)}
    if not status['compatible']:
        return {}, status
    baseline = pd.read_csv(source / 'comparison_by_season.csv', na_values=['undefined'])
    baseline = with_efficiency(baseline.rename(columns={'cumulative_reward': 'total_reward'}))
    expected = {(policy, season) for policy in diagnostic['policies'] for season in diagnostic['seasons']}
    if len(baseline) != len(expected) or set(zip(baseline.policy, baseline.season)) != expected:
        return {}, status | {'compatible': False, 'reason': 'Diagnostic summary has incomplete season coverage'}
    align = ['season', 'episode_days']
    checks = episodes[[*align, 'total_precipitation_mm']].merge(
        baseline[[*align, 'total_precipitation_mm']], on=align, suffixes=('', '_diagnostic'))
    status['checks']['same_precipitation_at_matching_episode_lengths'] = bool(np.allclose(
        checks.total_precipitation_mm, checks.total_precipitation_mm_diagnostic))
    if not status['checks']['same_precipitation_at_matching_episode_lengths']:
        return {}, status | {'compatible': False, 'reason': 'Diagnostic episode precipitation differs'}
    rows = []
    for policy, reference in baseline.groupby('policy'):
        # The reference has no checkpoint label, so use a separate policy identifier.
        matched = episodes.assign(reference_policy=policy).merge(
            reference[['season', *OUTCOMES]], on='season', suffixes=('', '_diagnostic'), validate='many_to_one')
        for metric in OUTCOMES:
            row = matched[['run_id', 'checkpoint_timestep', 'season', 'reference_policy']].copy()
            row['metric'] = metric
            row['value'] = matched[metric]
            row['reference'] = matched[f'{metric}_diagnostic']
            row['absolute_change'] = row.value - row.reference
            row['percentage_change'] = 100 * safe_ratio(row.absolute_change, row.reference.where(row.reference > 0))
            rows.append(row)
    return {'diagnostic_baselines': baseline, 'baseline_comparison': pd.concat(rows, ignore_index=True)}, status
