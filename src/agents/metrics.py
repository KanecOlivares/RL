"""Shared CSV schemas and trajectory summaries."""
import csv

import numpy as np

OBSERVATIONS = (
    'soil_water_fraction', 'elapsed_fraction', 'canopy_cover',
    'mean_temperature_scaled', 'precipitation_scaled', 'reference_et_scaled',
)
DAY_INFO = (
    'season', 'split', 'day', 'date', 'requested_irrigation_mm', 'actual_irrigation_mm',
    'soil_water_fraction', 'canopy_cover', 'biomass_t_ha', 'biomass_change_t_ha',
    'precipitation_mm', 'reference_et_mm', 'water_stress', 'drainage_mm',
    'growth_reward', 'irrigation_penalty', 'stress_penalty', 'total_reward',
    'termination_reason',
)
DAILY_FIELDS = (
    'training_timestep', 'episode_id', *DAY_INFO, 'executed_action', 'raw_action',
    *(f'obs_before_{name}' for name in OBSERVATIONS),
    *(f'obs_after_{name}' for name in OBSERVATIONS),
    'terminated', 'truncated',
)
EPISODE_FIELDS = (
    'episode_id', 'seed', 'season', 'start_timestep', 'end_timestep', 'episode_days',
    'termination_reason', 'total_reward', 'total_irrigation_mm', 'total_precipitation_mm',
    'final_biomass_t_ha', 'total_drainage_mm', 'water_stress_days', 'mean_soil_water_fraction',
    'mean_action', 'action_std', 'min_action', 'max_action',
    'lower_saturation_fraction', 'upper_saturation_fraction',
    'total_growth_reward', 'total_irrigation_penalty', 'total_stress_penalty',
)


def csv_writer(file, fields):
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    return writer


def daily_row(timestep, episode, before, action, after, info, terminated, truncated, raw=None):
    return {field: info[field] for field in DAY_INFO} | {
        'training_timestep': timestep, 'episode_id': episode,
        'executed_action': float(action[0]), 'raw_action': None if raw is None else float(raw[0]),
        **{f'obs_before_{name}': float(value) for name, value in zip(OBSERVATIONS, before, strict=True)},
        **{f'obs_after_{name}': float(value) for name, value in zip(OBSERVATIONS, after, strict=True)},
        'terminated': bool(terminated), 'truncated': bool(truncated),
    }


def summarize_episode(days, seed):
    first, last = days[0], days[-1]
    actions = np.array([day['executed_action'] for day in days])
    return dict(
        episode_id=first['episode_id'], seed=seed, season=first['season'],
        start_timestep=first['training_timestep'], end_timestep=last['training_timestep'],
        episode_days=len(days), termination_reason=last['termination_reason'],
        total_reward=sum(day['total_reward'] for day in days),
        total_irrigation_mm=sum(day['actual_irrigation_mm'] for day in days),
        total_precipitation_mm=sum(day['precipitation_mm'] for day in days),
        final_biomass_t_ha=last['biomass_t_ha'],
        total_drainage_mm=sum(day['drainage_mm'] for day in days),
        water_stress_days=sum(int(day['water_stress'] > 0) for day in days),
        mean_soil_water_fraction=float(np.mean([day['soil_water_fraction'] for day in days])),
        mean_action=float(actions.mean()), action_std=float(actions.std()),
        min_action=float(actions.min()), max_action=float(actions.max()),
        lower_saturation_fraction=float(np.mean(actions <= -0.95)),
        upper_saturation_fraction=float(np.mean(actions >= 0.95)),
        total_growth_reward=sum(day['growth_reward'] for day in days),
        total_irrigation_penalty=sum(day['irrigation_penalty'] for day in days),
        total_stress_penalty=sum(day['stress_penalty'] for day in days),
    )
